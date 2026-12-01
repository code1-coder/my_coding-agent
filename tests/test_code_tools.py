import asyncio
import json
import os
import shutil
import subprocess
import sys

import pytest

from coding_agent.agents.subagent import AgentPool
from coding_agent.security.permission import PermissionPipeline, Verdict, WorkspaceChecker, resolve_read_path
from coding_agent.tools import (
    ApplyPatchTool, BashTool, CodeOutlineTool, GitDiffTool, GitStatusTool, ReadFileTool, SearchCodeTool,
)
from coding_agent.tools.registry import ToolRegistry


def _process_running(pid):
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        api = ctypes.WinDLL("kernel32", use_last_error=True)
        api.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        api.OpenProcess.restype = wintypes.HANDLE
        api.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        api.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = api.OpenProcess(0x1000, False, pid)
        if not handle:
            assert ctypes.get_last_error() == 87
            return False
        try:
            code = wintypes.DWORD()
            assert api.GetExitCodeProcess(handle, ctypes.byref(code))
            return code.value == 259
        finally:
            api.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    from pathlib import Path

    status = Path(f"/proc/{pid}/stat")
    return not (status.exists() and status.read_text().split()[2] == "Z")


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["registry", "loop", "timeout", "parent_exits"])
async def test_bash_stops_real_process_tree(tmp_path, mode):
    from coding_agent.hooks.bus import EventType
    from coding_agent.loop import AgentLoop
    from coding_agent.providers.base import ProviderResponse
    from test_loop import MockProvider

    script = tmp_path / "process_tree.py"
    script.write_text(
        "import os, pathlib, subprocess, sys, time\n"
        "role = sys.argv[1]\n"
        "if role == 'parent':\n"
        "    subprocess.Popen([sys.executable, __file__, 'child'])\n"
        "pathlib.Path(role + '.pid').write_text(str(os.getpid()))\n"
        "print(role, flush=True)\n"
        "print(role + '-stderr', file=sys.stderr, flush=True)\n"
        "while True:\n"
        "    with open(role + '.log', 'a') as output:\n"
        "        output.write('heartbeat\\n')\n"
        f"    if role == 'parent' and {mode == 'parent_exits'}:\n"
        "        sys.exit(0)\n"
        "    time.sleep(0.02)\n", encoding="utf-8",
    )
    command = f'"{sys.executable}" "{script}" parent'
    tool = BashTool(tmp_path, timeout_seconds=2 if mode == "timeout" else 30)
    registry = ToolRegistry()
    registry.register_tool(tool)
    completed = []
    if mode == "loop":
        provider = MockProvider([ProviderResponse(content=[{
            "type": "tool_use", "id": "tree", "name": "bash", "input": {"command": command},
        }], stop_reason="tool_use")])
        loop = AgentLoop(provider, [], registry=registry)

        async def record(event):
            completed.append(event.data)

        loop.event_bus.subscribe(EventType.POST_TOOL_USE, record)

        async def run():
            async for event in loop.run([{"role": "user", "content": "run"}]):
                pass

        task = asyncio.create_task(run())
    else:
        task = asyncio.create_task(registry.dispatch("bash", {"command": command}, tool_use_id="tree"))
    try:
        async with asyncio.timeout(10):
            while not all((tmp_path / f"{role}.log").exists() for role in ("parent", "child")):
                if task.done():
                    pytest.fail(f"Command finished before readiness: {task.result()}")
                await asyncio.sleep(0.02)
        pids = [int((tmp_path / f"{role}.pid").read_text()) for role in ("parent", "child")]
        if mode == "parent_exits":
            async with asyncio.timeout(5):
                while _process_running(pids[0]):
                    await asyncio.sleep(0.02)
            assert _process_running(pids[1])
        else:
            assert all(_process_running(pid) for pid in pids)
        if mode == "timeout":
            result = await asyncio.wait_for(task, 10)
            assert result.execution["timed_out"] is True
            assert result.execution["cancelled"] is False
        else:
            task.cancel()
            await asyncio.sleep(0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError) as cancelled:
                await asyncio.wait_for(task, 10)
            assert task.cancelled()
            if mode == "loop":
                assert completed[-1]["execution"]["cancelled"] is True
                assert completed[-1]["execution"]["failure_stage"] == "cancelled"
            else:
                result = cancelled.value.result
                assert result.execution["cancelled"] is True
                assert result.execution["timed_out"] is False
                assert "parent" in result.execution["stdout"]
                assert "child-stderr" in result.execution["stderr"]
        assert not any(_process_running(pid) for pid in pids)
        snapshots = [(tmp_path / f"{role}.log").read_bytes() for role in ("parent", "child")]
        await asyncio.sleep(0.2)
        assert snapshots == [(tmp_path / f"{role}.log").read_bytes() for role in ("parent", "child")]
        followup = await tool.aexecute(f'"{sys.executable}" -c "print(123)"')
        assert followup.execution["exit_code"] == 0
        assert followup.content == "123"
        print(f"{mode}: stopped PIDs={pids}; heartbeat unchanged; next command=123")
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_during_cleanup, confirm", [(True, True), (True, False), (False, False)])
async def test_bash_preserves_cancellation_during_timeout_cleanup(tmp_path, monkeypatch, cancel_during_cleanup, confirm):
    waiting = asyncio.Event()
    release = asyncio.Event()
    wait = asyncio.subprocess.Process.wait

    async def delayed_wait(process):
        exit_code = await wait(process)
        waiting.set()
        await release.wait()
        if not confirm:
            raise OSError("Process wait confirmation unavailable")
        return exit_code

    monkeypatch.setattr(asyncio.subprocess.Process, "wait", delayed_wait)
    script = tmp_path / "long_running.py"
    script.write_text(
        "import os, pathlib, time\n"
        "pathlib.Path('command.pid').write_text(str(os.getpid()))\n"
        "print('command started', flush=True)\n"
        "time.sleep(30)\n", encoding="utf-8",
    )
    registry = ToolRegistry()
    registry.register_tool(BashTool(tmp_path, timeout_seconds=2))
    task = asyncio.create_task(registry.dispatch("bash", {"command": f'"{sys.executable}" "{script}"'}))
    try:
        # 命令只会在超时终止后进入回收等待。暂停确认，稳定地在该窗口取消。
        await asyncio.wait_for(waiting.wait(), 10)
        pid = int((tmp_path / "command.pid").read_text())
        if cancel_during_cleanup:
            assert task.cancel()
            await asyncio.sleep(0)
            assert task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
            release.set()
            with pytest.raises(asyncio.CancelledError) as cancelled:
                await asyncio.wait_for(task, 10)
            assert task.cancelled()
            result = cancelled.value.result
        else:
            release.set()
            result = await asyncio.wait_for(task, 10)

        assert result.execution["timed_out"] is True
        assert result.execution["cancelled"] is confirm
        assert result.execution["termination_confirmed"] is confirm
        assert result.execution["failure_stage"] == ("cancelled" if confirm else "cleanup")
        assert result.execution["stdout"].strip() == "command started"
        assert not _process_running(pid)
        if not confirm:
            assert "Process wait confirmation unavailable" in result.error
    finally:
        release.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_bash_cancel_during_process_creation(tmp_path, monkeypatch):
    factory_name = "create_subprocess_exec"
    original = getattr(asyncio, factory_name)
    started = asyncio.Event()
    release = asyncio.Event()
    processes = []

    async def delayed_spawn(*arguments, **options):
        process = await original(*arguments, **options)
        processes.append(process)
        started.set()
        await release.wait()
        return process

    monkeypatch.setattr(asyncio, factory_name, delayed_spawn)
    task = asyncio.create_task(BashTool(tmp_path).aexecute(
        f'"{sys.executable}" -c "import time; time.sleep(2); print(456)"',
    ))
    try:
        await asyncio.wait_for(started.wait(), 5)
        task.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 10)
        assert all(process.returncode is not None for process in processes)
        assert not any(_process_running(process.pid) for process in processes)
    finally:
        release.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["cancel", "timeout", "parent_exits"])
async def test_bash_stops_detached_descendants_with_redirected_output(tmp_path, mode):
    """EOF and an exited Shell must not hide a double-forked/session-detached writer."""
    script = tmp_path / "detached.py"
    script.write_text(
        "import os, pathlib, subprocess, sys, time\n"
        "role = sys.argv[1]\n"
        "if role in ('parent', 'launcher'):\n"
        "    subprocess.Popen([sys.executable, __file__, 'launcher' if role == 'parent' else 'worker'],\n"
        "                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,\n"
        "                     start_new_session=os.name != 'nt')\n"
        "if role == 'launcher':\n"
        "    sys.exit(0)\n"
        "pathlib.Path(role + '.pid').write_text(str(os.getpid()))\n"
        f"if role == 'parent' and {mode == 'parent_exits'}:\n"
        "    sys.exit(0)\n"
        "started = time.monotonic()\n"
        "while True:\n"
        "    with open(role + '.log', 'a') as output:\n"
        "        output.write('heartbeat\\n')\n"
        "    if time.monotonic() - started > 1:\n"
        "        pathlib.Path(role + '.late').write_text('late modification')\n"
        "    time.sleep(0.01)\n", encoding="utf-8",
    )
    tool = BashTool(tmp_path, timeout_seconds=0.8 if mode == "timeout" else 30)
    task = asyncio.create_task(tool.aexecute(f'"{sys.executable}" "{script}" parent'))
    try:
        async with asyncio.timeout(10):
            while not (tmp_path / "worker.log").exists():
                if task.done():
                    pytest.fail(f"Command finished before detached worker readiness: {task.result()}")
                await asyncio.sleep(0.01)
        pids = [int((tmp_path / f"{role}.pid").read_text()) for role in ("parent", "worker")]
        assert _process_running(pids[1])
        if mode == "parent_exits":
            async with asyncio.timeout(5):
                while _process_running(pids[0]):
                    await asyncio.sleep(0.01)
            assert not task.done(), "Detached writer must keep execution supervised after Shell EOF"
        if mode == "timeout":
            result = await asyncio.wait_for(task, 10)
            assert result.execution["timed_out"] is True
        else:
            task.cancel()
            await asyncio.sleep(0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError) as cancelled:
                await asyncio.wait_for(task, 10)
            result = cancelled.value.result
            assert result.execution["cancelled"] is True
        assert result.execution["termination_confirmed"] is True
        assert not any(_process_running(pid) for pid in pids)
        if sys.platform == "linux":
            from pathlib import Path

            assert not any(Path(f"/proc/{pid}").exists() for pid in pids), "Descendants must also be reaped"
        snapshot = (tmp_path / "worker.log").read_bytes()
        await asyncio.sleep(1.1)
        assert (tmp_path / "worker.log").read_bytes() == snapshot
        assert not list(tmp_path.glob("*.late"))
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform not in ("win32", "linux"), reason="需要进程树监管")
async def test_bash_normal_exit_waits_for_detached_child(tmp_path):
    script = tmp_path / "normal_exit.py"
    script.write_text(
        "import os, pathlib, subprocess, sys, time\n"
        "if len(sys.argv) == 1:\n"
        "    pathlib.Path('parent.pid').write_text(str(os.getpid()))\n"
        "    subprocess.Popen([sys.executable, __file__, 'child'], stdin=subprocess.DEVNULL,\n"
        "                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,\n"
        "                     start_new_session=os.name != 'nt')\n"
        "    sys.exit(17)\n"
        "pathlib.Path('ready').write_text(str(os.getpid()))\n"
        "while not pathlib.Path('release').exists(): time.sleep(0.01)\n"
        "pathlib.Path('finished').touch()\n", encoding="utf-8",
    )
    task = asyncio.create_task(BashTool(tmp_path).aexecute(f'"{sys.executable}" "{script}"'))
    try:
        async with asyncio.timeout(10):
            while not (tmp_path / "ready").exists() or _process_running(int((tmp_path / "parent.pid").read_text())):
                await asyncio.sleep(0.01)
        assert not task.done()
    finally:
        (tmp_path / "release").touch()
        result = await asyncio.wait_for(task, 10)
    assert (tmp_path / "finished").exists()
    assert not _process_running(int((tmp_path / "ready").read_text()))
    assert result.execution["exit_code"] == 17
    assert result.execution["termination_confirmed"] is True


@pytest.mark.asyncio
async def test_bash_refuses_unverified_platform_before_launch(tmp_path, monkeypatch):
    if os.name == "nt":
        pytest.skip("Unix platform guard")
    monkeypatch.setattr(sys, "platform", "darwin")
    result = await BashTool(tmp_path).aexecute("touch should-not-exist")
    assert result.execution["failure_stage"] == "startup"
    assert result.execution["termination_confirmed"] is None
    assert not (tmp_path / "should-not-exist").exists()


@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform != "linux", reason="Linux supervisor protocol")
@pytest.mark.parametrize("evidence", ["missing", "failed"])
async def test_bash_requires_supervisor_completion_evidence(tmp_path, monkeypatch, evidence):
    helper = tmp_path / "broken_supervisor.py"
    helper.write_text(
        "import socket, sys\n"
        "control = socket.socket(fileno=int(sys.argv[1]))\n"
        + ("control.sendall(b'{\"tree_stopped\": false, \"error\": \"not reaped\"}\\n')\n"
           if evidence == "failed" else ""), encoding="utf-8",
    )
    original = asyncio.create_subprocess_exec

    async def broken_supervisor(*arguments, **options):
        return await original(arguments[0], str(helper), *arguments[2:], **options)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", broken_supervisor)
    result = await BashTool(tmp_path).aexecute("echo never-launched")
    assert result.error
    assert result.execution["failure_stage"] == "supervision"
    assert result.execution["termination_confirmed"] is False
    assert result.execution["cancelled"] is False


@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform != "linux", reason="Linux subreaper setup")
async def test_bash_fails_before_launch_if_subreaper_unavailable(tmp_path, monkeypatch):
    from coding_agent.tools import _process_supervisor

    class UnavailableKernel:
        def prctl(self, *args):
            return -1

    monkeypatch.setattr(_process_supervisor.ctypes, "CDLL", lambda *a, **kw: UnavailableKernel())
    with pytest.raises(OSError, match="subreaper"):
        _process_supervisor.supervise("touch never-launched", None)
    assert not (tmp_path / "never-launched").exists()


@pytest.mark.asyncio
@pytest.mark.skipif(os.name != "nt", reason="Windows Job evidence")
async def test_bash_does_not_claim_cancellation_when_job_confirmation_fails(tmp_path, monkeypatch):
    from coding_agent.tools.builtin import _WindowsProcessJob

    async def unconfirmed(self):
        raise RuntimeError("Job accounting unavailable")

    monkeypatch.setattr(_WindowsProcessJob, "wait", unconfirmed)
    task = asyncio.create_task(BashTool(tmp_path).aexecute(
        f'"{sys.executable}" -c "import pathlib,time; pathlib.Path(\'ready\').touch(); time.sleep(30)"'))
    try:
        async with asyncio.timeout(5):
            while not (tmp_path / "ready").exists():
                await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError) as cancelled:
            await asyncio.wait_for(task, 10)
        execution = cancelled.value.result.execution
        assert execution["cancelled"] is False
        assert execution["termination_confirmed"] is False
        assert execution["failure_stage"] == "cleanup"
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


def test_bash_preserves_exit_code_and_output(tmp_path):
    result = BashTool(tmp_path).execute(
        'python -c "import sys; print(\'stdout\'); print(\'stderr\', file=sys.stderr); sys.exit(7)"'
    )
    assert result.error == "Error: Command exited with code 7"
    assert result.content == "stdout\nstderr"
    assert result.execution["exit_code"] == 7
    assert result.execution["stdout"].strip() == "stdout"
    assert result.execution["stderr"].strip() == "stderr"
    assert result.execution["timed_out"] is False
    assert result.execution["truncated"] is False
    assert result.to_dict()["is_error"] is True


@pytest.mark.skipif(os.name != "nt", reason="Windows native exit codes")
@pytest.mark.parametrize("exit_code", [0x80000000, 0xC0000005, 0xFFFFFFFF], ids=lambda code: f"{code:#010x}")
def test_bash_preserves_windows_native_exit_code(tmp_path, exit_code):
    script = f"import ctypes; ctypes.windll.kernel32.ExitProcess(ctypes.c_uint32({exit_code}))"
    command = f'"{sys.executable}" -c "{script}"'
    direct = subprocess.run(command, shell=True, cwd=tmp_path, timeout=10)
    assert direct.returncode == exit_code

    result = BashTool(tmp_path, timeout_seconds=10).execute(command)

    assert result.execution["exit_code"] == direct.returncode
    assert result.execution["failure_stage"] == "nonzero_exit"
    assert result.execution["termination_confirmed"] is True
    tool_result = result.to_dict()
    assert tool_result["is_error"] is True
    assert json.loads(tool_result["content"])["exit_code"] == exit_code


def test_bash_success_has_zero_exit_code(tmp_path):
    result = BashTool(tmp_path).execute('python -c "print(42)"')
    assert result.error is None
    assert result.content == "42"
    assert result.execution["exit_code"] == 0
    assert result.execution["duration_ms"] >= 0
    assert result.execution["cancelled"] is False
    assert '"exit_code": 0' in result.to_dict()["content"]


def test_bash_reports_output_truncation_and_nonzero_exit(tmp_path):
    result = BashTool(tmp_path).execute(
        'python -c "import sys; sys.stdout.write(\'x\' * 50001); sys.exit(7)"'
    )
    assert result.error == "Error: Command exited with code 7"
    assert result.execution["exit_code"] == 7
    assert result.execution["stdout"] == "x" * 50000
    assert result.execution["stderr"] == ""
    assert result.execution["truncated"] is True
    assert result.execution["failure_stage"] == "nonzero_exit"
    assert result.to_dict()["is_error"] is True


def test_bash_reports_timeout_and_startup_failure(tmp_path):
    timed_out = BashTool(tmp_path, timeout_seconds=0.01).execute(
        'python -c "import time; time.sleep(0.2)"'
    )
    assert timed_out.error == "Error: Timeout (0.01s)"
    assert timed_out.execution["exit_code"] is None
    assert timed_out.execution["timed_out"] is True
    assert timed_out.execution["cancelled"] is False
    assert timed_out.execution["failure_stage"] == "timeout"
    assert timed_out.to_dict()["is_error"] is True

    startup_failed = BashTool(tmp_path / "missing-workdir").execute("echo never")
    assert startup_failed.error
    assert startup_failed.execution["exit_code"] is None
    assert startup_failed.execution["timed_out"] is False
    assert startup_failed.execution["failure_stage"] == "startup"
    assert startup_failed.to_dict()["is_error"] is True


def test_bash_rejects_empty_command_with_structured_failure(tmp_path):
    result = BashTool(tmp_path).execute("   ")
    assert result.error == "Error: command must be a non-empty string"
    assert result.execution["failure_stage"] == "validation"
    assert result.execution["exit_code"] is None


def test_read_file_segments_and_legacy_output(tmp_path):
    (tmp_path / "source.py").write_text("first\nsecond\nthird\nfourth\n", encoding="utf-8")
    tool = ReadFileTool(tmp_path)
    assert tool.execute("source.py") == "first\nsecond\nthird\nfourth"
    assert tool.execute("source.py", start_line=2, end_line=3).startswith("2: second\n3: third")
    assert "next start_line=4" in tool.execute("source.py", start_line=2, end_line=3)
    assert tool.execute("source.py", start_line=3, limit=1, show_line_numbers=False).startswith("third\n")
    for arguments in ({"start_line": 0}, {"limit": -1}, {"start_line": 8},
                      {"start_line": 3, "end_line": 2}):
        assert tool.execute("source.py", **arguments).startswith("Error:")
    assert tool.execute("../outside").startswith("Error:")


def test_read_path_resolves_host_absolute_path(tmp_path):
    workdir = tmp_path / "workspace"
    workdir.mkdir()
    external_file = tmp_path / "outside.md"
    external_file.write_text("outside", encoding="utf-8")
    assert resolve_read_path(workdir, str(external_file)) == external_file.resolve()


def test_read_path_maps_windows_drive_path_to_wsl_mount(tmp_path, monkeypatch):
    from coding_agent.security.permission import _resolve_wsl_drive_path

    mount = tmp_path / "drive-c"
    external_file = mount / "Users" / "wang" / "Desktop" / "report.md"
    external_file.parent.mkdir(parents=True)
    external_file.write_text("mounted", encoding="utf-8")
    monkeypatch.setattr("coding_agent.security.permission._wsl_drive_mount", lambda _drive: mount)

    resolved = _resolve_wsl_drive_path(r"C:\Users\wang\Desktop\report.md")

    assert resolved == external_file.resolve()


def test_wsl_drive_path_rejects_unmounted_drive(tmp_path, monkeypatch):
    from coding_agent.security.permission import _resolve_wsl_drive_path

    monkeypatch.setattr("coding_agent.security.permission._wsl_drive_mount", lambda _drive: tmp_path / "missing")

    with pytest.raises(ValueError, match="无法访问 Windows 盘符 C:"):
        _resolve_wsl_drive_path(r"C:\Users\wang\Desktop\report.md")


@pytest.mark.skipif(shutil.which("rg") is None, reason="requires ripgrep")
def test_search_code_literal_regex_context_and_limits(tmp_path):
    (tmp_path / "main.py").write_text("before\ncall(x)\nCALL(x)\ncallZx\nafter\n", encoding="utf-8")
    (tmp_path / "other.txt").write_text("call(x)", encoding="utf-8")
    (tmp_path / ".hidden.py").write_text("call(x)", encoding="utf-8")
    tool = SearchCodeTool(tmp_path)
    result = json.loads(tool.execute("call(x)", file_glob="*.py", context_lines=1))
    matches = [row for row in result["results"] if row["is_match"]]
    assert [(row["path"], row["line"]) for row in matches] == [("main.py", 2)]
    assert any(not row["is_match"] for row in result["results"])
    result = json.loads(tool.execute("call(x)", case_sensitive=False, file_glob="*.py", max_results=1))
    assert result["match_count"] == 1 and result["truncated"]
    result = json.loads(tool.execute("call.x", regex=True, file_glob="*.py"))
    assert result["match_count"] == 2
    assert json.loads(tool.execute("nothing"))["results"] == []
    with pytest.raises(RuntimeError, match="ripgrep failed"):
        tool.execute("[", regex=True)
    with pytest.raises(ValueError, match="工作区"):
        tool.execute("anything", path="..")


@pytest.mark.skipif(shutil.which("rg") is None or shutil.which("git") is None, reason="requires rg and Git")
def test_search_respects_gitignore(tmp_path):
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    (tmp_path / ".gitignore").write_text("ignored.py\n", encoding="utf-8")
    (tmp_path / "ignored.py").write_text("secret_match", encoding="utf-8")
    (tmp_path / "visible.py").write_text("secret_match", encoding="utf-8")
    rows = json.loads(SearchCodeTool(tmp_path).execute("secret_match", file_glob="*.py"))["results"]
    assert [row["path"] for row in rows] == ["visible.py"]


def test_tools_reject_symlink_targets(tmp_path):
    target = tmp_path / "target.py"
    target.write_text("value = 1\n", encoding="utf-8")
    link = tmp_path / "link.py"
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("symlink creation unavailable")
    with pytest.raises(ValueError, match="symlink"):
        SearchCodeTool(tmp_path).execute("value", path="link.py")
    with pytest.raises(ValueError, match="symlink"):
        ApplyPatchTool(tmp_path).execute("*** Begin Patch\n*** Delete File: link.py\n*** End Patch")
    assert target.read_text() == "value = 1\n"


def test_search_missing_dependency_is_explicit(tmp_path, monkeypatch):
    monkeypatch.setattr("coding_agent.tools.code.shutil.which", lambda name: None)
    with pytest.raises(RuntimeError, match="ripgrep"):
        SearchCodeTool(tmp_path).execute("example")


def test_search_without_dependencies_reads_explicit_file(tmp_path, monkeypatch):
    (tmp_path / "example.py").write_text("before\n调用(value)\n调用(other)\nafter\n", encoding="utf-8")
    monkeypatch.setattr("coding_agent.tools.code.shutil.which", lambda name: None)
    tool = SearchCodeTool(tmp_path)
    result = json.loads(tool.execute("调用", path="example.py", context_lines=1))
    assert result["backend"] == "python_file"
    assert result["fallback_reason"] == "rg_unavailable"
    assert result["match_count"] == 2
    assert [row["line"] for row in result["results"]] == [1, 2, 3, 4]
    assert not result["truncated"] and result["warnings"]
    limited = json.loads(tool.execute("调用", path="example.py", max_results=1))
    assert limited["match_count"] == 1 and limited["truncated"]
    with pytest.raises(ValueError, match="regex"):
        tool.execute("调用", path="example.py", regex=True)
    with pytest.raises(ValueError, match="file_glob"):
        tool.execute("调用", path="example.py", file_glob="*.{py,pyi}")
    with pytest.raises(ValueError, match="工作区"):
        tool.execute("调用", path="../example.py")


@pytest.mark.asyncio
async def test_external_search_grant_is_exact_and_separate_from_reading(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", "")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    source = tmp_path / "source.py"
    source.write_text("value = 1\n", encoding="utf-8")
    sibling = tmp_path / "sibling.py"
    sibling.write_text("value = 2\n", encoding="utf-8")
    registry = ToolRegistry()
    for tool in (SearchCodeTool(workspace), ReadFileTool(workspace),
                 CodeOutlineTool(workspace), ApplyPatchTool(workspace)):
        registry.register_tool(tool)

    async def approve(*_args):
        return True

    pipeline = PermissionPipeline([WorkspaceChecker(workspace)], approval_handler=approve)
    params = {"pattern": "value", "path": str(source)}
    async with pipeline.authorize("search_code", params) as (verdict, _reason):
        assert verdict == Verdict.ALLOW
        result = await registry.dispatch("search_code", params)
        assert not result.error
        assert json.loads(result.content)["results"][0]["path"] == source.as_posix()
        for target in (sibling, source.parent):
            denied = await registry.dispatch("search_code", {**params, "path": str(target)})
            assert denied.error and "路径逃逸工作区" in denied.error
        for name in ("read_file", "code_outline"):
            denied = await registry.dispatch(name, {"path": str(source)})
            assert denied.error and "路径逃逸工作区" in denied.error
        denied = await registry.dispatch("apply_patch", {
            "patch": f"*** Begin Patch\n*** Delete File: {source.as_posix()}\n*** End Patch"})
        assert denied.error
        other_workspace = tmp_path / "other-workspace"
        other_workspace.mkdir()
        with pytest.raises(ValueError, match="路径逃逸工作区"):
            SearchCodeTool(other_workspace).execute(**params)
    denied = await registry.dispatch("search_code", params)
    assert denied.error and "路径逃逸工作区" in denied.error
    async with pipeline.authorize("read_file", {"path": str(source)}):
        result = await registry.dispatch("read_file", {"path": str(source)})
        assert not result.error and result.content == "value = 1"
        denied = await registry.dispatch("search_code", params)
        assert denied.error and "路径逃逸工作区" in denied.error
    verdict, _reason = await pipeline.check("search_code", params)
    assert verdict == Verdict.ALLOW
    denied = await registry.dispatch("search_code", params)
    assert denied.error and "路径逃逸工作区" in denied.error
    assert source.read_text(encoding="utf-8") == "value = 1\n"


@pytest.mark.asyncio
async def test_external_search_scopes_are_isolated_during_concurrent_execution(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", "")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    sources = [tmp_path / "left.py", tmp_path / "right.py"]
    for source in sources:
        source.write_text(f"value = '{source.stem}'\n", encoding="utf-8")
    (workspace / "local.py").write_text("local_value = 1\n", encoding="utf-8")
    registry = ToolRegistry()
    registry.register_tool(SearchCodeTool(workspace))

    async def approve(*_args):
        return True

    pipeline = PermissionPipeline([WorkspaceChecker(workspace)], approval_handler=approve)
    ready = 0
    all_ready = asyncio.Event()

    async def search(source, other):
        nonlocal ready
        params = {"pattern": "value", "path": str(source)}
        async with pipeline.authorize("search_code", params):
            ready += 1
            if ready == 2:
                all_ready.set()
            await all_ready.wait()
            result = await registry.dispatch("search_code", params)
            denied = await registry.dispatch("search_code", {**params, "path": str(other)})
            assert denied.error and "路径逃逸工作区" in denied.error
            local = await registry.dispatch("search_code", {"pattern": "local_value", "path": "local.py"})
            assert not local.error
            assert json.loads(local.content)["results"][0]["path"] == "local.py"
            assert not result.error
            return json.loads(result.content)["results"][0]

    results = await asyncio.wait_for(asyncio.gather(search(*sources), search(*reversed(sources))), 5)
    assert [row["path"] for row in results] == [source.as_posix() for source in sources]
    assert [row["text"] for row in results] == ["value = 'left'", "value = 'right'"]


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["params", "directory_link", "file_to_directory"])
async def test_external_search_rejects_target_changed_during_approval(tmp_path, monkeypatch, change):
    monkeypatch.setenv("PATH", "")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    scope = tmp_path / "approved"
    scope.mkdir()
    source = scope / "report.md"
    source.write_text("approved value\n", encoding="utf-8")
    other = tmp_path / "unapproved"
    other.mkdir()
    (other / source.name).write_text("unapproved value\n", encoding="utf-8")
    params = {"pattern": "value", "path": str(source)}

    async def approve(_name, arguments, _reason):
        if change == "params":
            arguments["path"] = str(other / source.name)
        elif change == "file_to_directory":
            source.unlink()
            source.mkdir()
            (source / "unapproved.md").write_text("unapproved value\n", encoding="utf-8")
        else:
            scope.rename(tmp_path / "original")
            if os.name == "nt":
                subprocess.run([os.environ["COMSPEC"], "/c", "mklink", "/J", str(scope), str(other)],
                               check=True, capture_output=True)
            else:
                scope.symlink_to(other, target_is_directory=True)
        return True

    pipeline = PermissionPipeline([WorkspaceChecker(workspace)], approval_handler=approve)
    registry = ToolRegistry()
    registry.register_tool(SearchCodeTool(workspace))
    async with pipeline.authorize("search_code", params) as (verdict, _reason):
        assert verdict == Verdict.ALLOW
        denied = await registry.dispatch("search_code", params)
        assert denied.error and "路径逃逸工作区" in denied.error
        assert "unapproved value" not in denied.content
    if change == "directory_link":
        async with pipeline.authorize("search_code", params) as (verdict, reason):
            assert verdict == Verdict.DENY and "symlinks or junctions" in reason


@pytest.mark.asyncio
async def test_cancelled_external_search_revokes_grant_after_cleanup(tmp_path, monkeypatch):
    import threading

    monkeypatch.setenv("PATH", "")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    source = tmp_path / "external.py"
    source.write_text("value = 1\n", encoding="utf-8")
    tool = SearchCodeTool(workspace)
    registry = ToolRegistry()
    registry.register_tool(tool)
    entered, stopped = threading.Event(), threading.Event()
    original = tool._read_search_file

    def controlled_read(run, target, remaining):
        entered.set()
        try:
            while not run.stopped.wait(0.01):
                run.check()
            run.check()
        finally:
            stopped.set()

    monkeypatch.setattr(tool, "_read_search_file", controlled_read)

    async def approve(*_args):
        return True

    pipeline = PermissionPipeline([WorkspaceChecker(workspace)], approval_handler=approve)
    params = {"pattern": "value", "path": str(source)}

    async def search():
        try:
            async with pipeline.authorize("search_code", params):
                await registry.dispatch("search_code", params)
        except asyncio.CancelledError:
            denied = await registry.dispatch("search_code", params)
            assert denied.error and "路径逃逸工作区" in denied.error
            raise

    pending = asyncio.create_task(search())
    try:
        async with asyncio.timeout(3):
            while not entered.is_set():
                await asyncio.sleep(0.01)
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(pending, 3)
    finally:
        pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)
    assert stopped.is_set()
    monkeypatch.setattr(tool, "_read_search_file", original)
    async with pipeline.authorize("search_code", params):
        result = await registry.dispatch("search_code", params)
        assert not result.error and json.loads(result.content)["match_count"] == 1


@pytest.mark.skipif(shutil.which("git") is None, reason="requires Git")
def test_search_fallback_uses_real_git_ignore_rules(tmp_path, monkeypatch):
    git = shutil.which("git")
    subprocess.run([git, "init"], cwd=tmp_path, check=True, capture_output=True)
    tracked = tmp_path / "tracked.py"
    tracked.write_text("marker\n", encoding="utf-8")
    subprocess.run([git, "add", "tracked.py"], cwd=tmp_path, check=True, capture_output=True)
    (tmp_path / ".gitignore").write_text("tracked.py\nignored.py\n*.txt\n!keep.txt\n", encoding="utf-8")
    (tmp_path / "ignored.py").write_text("marker\n", encoding="utf-8")
    (tmp_path / "visible.py").write_text("before\nmarker\nafter\n", encoding="utf-8")
    (tmp_path / "keep.txt").write_text("marker\n", encoding="utf-8")
    (tmp_path / ".hidden.py").write_text("marker\n", encoding="utf-8")
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested" / ".gitignore").write_text("*.py\n!keep.py\n", encoding="utf-8")
    (tmp_path / "nested" / "skip.py").write_text("marker\n", encoding="utf-8")
    (tmp_path / "nested" / "keep.py").write_text("marker\n", encoding="utf-8")
    (tmp_path / "deps").mkdir()
    (tmp_path / "deps" / ".rgignore").write_text("*\n", encoding="utf-8")
    with (tmp_path / ".gitignore").open("a", encoding="utf-8") as source:
        source.write("deps/\n")
    monkeypatch.setattr("coding_agent.tools.code.shutil.which",
                        lambda name: git if os.path.splitext(os.path.basename(name))[0].lower() == "git" else None)
    tool = SearchCodeTool(tmp_path)
    result = json.loads(tool.execute("marker"))
    assert result["backend"] == "python_git"
    assert [row["path"] for row in result["results"]] == ["keep.txt", "nested/keep.py", "visible.py"]
    assert not result["truncated"]
    assert json.loads(tool.execute("before", file_glob="*.py"))["match_count"] == 1
    (tmp_path / ".rgignore").write_text("visible.py\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="rgignore"):
        tool.execute("marker")


@pytest.mark.parametrize("kind", ["binary", "encoding", "large", "read_budget", "output_budget"])
def test_search_fallback_reports_incomplete_coverage(tmp_path, monkeypatch, kind):
    monkeypatch.setattr("coding_agent.tools.code.shutil.which", lambda name: None)
    source = tmp_path / "source.py"
    source.write_bytes({"binary": b"needle\0", "encoding": b"needle\xff",
                        "large": b"n" * (2 * 1024 * 1024 + 1)}.get(kind, b"needle\n"))
    tool = SearchCodeTool(tmp_path)
    if kind == "read_budget":
        monkeypatch.setattr(tool, "_MAX_READ_BYTES", 2)
    if kind == "output_budget":
        monkeypatch.setattr(tool, "_MAX_OUTPUT_BYTES", 2050)
    result = json.loads(tool.execute("needle", path="source.py"))
    assert result["truncated"] and result["truncation_reasons"]
    assert result["results"] == [] and result["match_count"] == 0


def test_search_fallback_dependency_cache_recovers_and_does_not_cache_results(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", "")
    source = tmp_path / "source.py"
    source.write_text("first\n", encoding="utf-8")
    tool = SearchCodeTool(tmp_path)
    assert json.loads(tool.execute("first", path="source.py"))["backend"] == "python_file"
    source.write_text("second\n", encoding="utf-8")
    assert json.loads(tool.execute("first", path="source.py"))["match_count"] == 0
    assert json.loads(tool.execute("second", path="source.py"))["match_count"] == 1


@pytest.mark.skipif(shutil.which("rg") is None, reason="requires ripgrep")
def test_search_restores_rg_when_path_changes(tmp_path, monkeypatch):
    original_path = os.environ["PATH"]
    (tmp_path / "source.py").write_text("value\n", encoding="utf-8")
    monkeypatch.setenv("PATH", "")
    tool = SearchCodeTool(tmp_path)
    assert json.loads(tool.execute("value", path="source.py"))["backend"] == "python_file"
    monkeypatch.setenv("PATH", original_path)
    assert json.loads(tool.execute("value", path="source.py"))["backend"] == "rg"


@pytest.mark.skipif(shutil.which("rg") is None, reason="requires ripgrep")
def test_search_supports_relative_path_and_expired_dependency_cache(tmp_path, monkeypatch):
    from pathlib import Path

    rg = shutil.which("rg")
    folder = tmp_path / "bin"
    folder.mkdir()
    source = tmp_path / "source.py"
    source.write_text("value\n", encoding="utf-8")
    monkeypatch.setenv("PATH", "bin")
    tool = SearchCodeTool(tmp_path)
    assert json.loads(tool.execute("value", path="source.py"))["backend"] == "python_file"
    shutil.copy2(rg, folder / Path(rg).name)
    monkeypatch.setattr(tool, "_capability_time", tool._capability_time - 31)
    assert json.loads(tool.execute("value", path="source.py"))["backend"] == "rg"
    (folder / Path(rg).name).unlink()
    assert json.loads(tool.execute("value", path="source.py"))["backend"] == "python_file"


@pytest.mark.parametrize("kind", ["hidden", "git_metadata", "missing", "time_limit"])
def test_search_fallback_rejects_unsafe_paths_and_reports_timeout(tmp_path, monkeypatch, kind):
    from coding_agent.tools.code import _SearchRun

    monkeypatch.setenv("PATH", "")
    source = tmp_path / ".hidden.py" if kind == "hidden" else tmp_path / "source.py"
    source.write_text("value\n", encoding="utf-8")
    tool = SearchCodeTool(tmp_path)
    if kind == "hidden":
        assert json.loads(tool.execute("value", path=source.name))["results"] == []
    elif kind == "git_metadata":
        (tmp_path / ".git").mkdir()
        (tmp_path / ".git" / "config").write_text("value", encoding="utf-8")
        with pytest.raises(ValueError, match="metadata"):
            tool.execute("value", path=".git/config")
    elif kind == "missing":
        with pytest.raises(FileNotFoundError):
            tool.execute("value", path="missing.py")
    else:
        run = _SearchRun()
        run.deadline = 0
        result = json.loads(tool._execute(run, "value", path="source.py"))
        assert result["truncated"] and result["truncation_reasons"] == ["time_budget"]


@pytest.mark.asyncio
async def test_search_cancellation_waits_for_scanner_cleanup(tmp_path, monkeypatch):
    import threading

    monkeypatch.setattr("coding_agent.tools.code.shutil.which", lambda name: None)
    (tmp_path / "source.py").write_text("value\n", encoding="utf-8")
    tool = SearchCodeTool(tmp_path)
    entered, stopped = threading.Event(), threading.Event()

    def slow_read(run, target, remaining):
        entered.set()
        try:
            while not run.stopped.wait(0.01):
                run.check()
            run.check()
        finally:
            stopped.set()

    monkeypatch.setattr(tool, "_read_search_file", slow_read)
    registry = ToolRegistry()
    registry.register_tool(tool)
    pending = asyncio.create_task(registry.dispatch("search_code", {"pattern": "value", "path": "source.py"}))
    for _ in range(300):
        if entered.is_set():
            break
        await asyncio.sleep(0.01)
    assert entered.is_set()
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(pending, 3)
    assert stopped.is_set()


@pytest.mark.asyncio
@pytest.mark.parametrize("stop_mode", ["cancel", "timeout"])
async def test_search_subprocess_stop_reaps_real_process(tmp_path, stop_mode):
    from coding_agent.tools.code import _SearchRun

    run = _SearchRun()
    command = [sys.executable, "-c",
               "import os,pathlib,time; pathlib.Path('worker.pid').write_text(str(os.getpid())); time.sleep(30)"]
    pending = asyncio.create_task(asyncio.to_thread(run.command, command, tmp_path))
    for _ in range(300):
        if (tmp_path / "worker.pid").exists():
            break
        await asyncio.sleep(0.01)
    assert (tmp_path / "worker.pid").exists()
    pid = int((tmp_path / "worker.pid").read_text())
    if stop_mode == "cancel":
        run.stopped.set()
    else:
        run.deadline = 0
    with pytest.raises(asyncio.CancelledError if stop_mode == "cancel" else TimeoutError):
        await asyncio.wait_for(pending, 3)
    assert not _process_running(pid)


def test_python_outline_nested_async_and_no_execution(tmp_path):
    (tmp_path / "source.py").write_text(
        "import os\nraise RuntimeError('must not execute')\nclass Example:\n"
        "    @staticmethod\n    async def run(value: int = 2) -> str:\n"
        "        def nested():\n            return value\n        return str(nested())\n", encoding="utf-8")
    result = json.loads(CodeOutlineTool(tmp_path).execute("source.py"))
    symbols = {entry.get("name"): entry for entry in result["symbols"]}
    method = symbols["Example.run"]
    assert method["signature"] == "async def run(value: int=2) -> str"
    assert method["line"] == 4 and method["end_line"] == 8
    assert method["decorators"] == ["staticmethod"]
    assert "Example.run.nested" in symbols
    assert json.loads(CodeOutlineTool(tmp_path).execute("source.py", max_symbols=1))["truncated"]
    (tmp_path / "bad.py").write_text("def broken(", encoding="utf-8")
    with pytest.raises(SyntaxError):
        CodeOutlineTool(tmp_path).execute("bad.py")


def test_patch_add_update_move_delete_and_crlf(tmp_path):
    tool = ApplyPatchTool(tmp_path)
    tool.execute("*** Begin Patch\n*** Add File: src/new.py\n+first\n+second\n*** End Patch")
    assert (tmp_path / "src/new.py").read_bytes() == b"first\nsecond\n"
    (tmp_path / "existing.py").write_bytes(b"first\r\nsecond\r\n")
    tool.execute("*** Begin Patch\n*** Update File: existing.py\n*** Move to: moved.py\n@@\n first\n-second\n+changed\n*** Delete File: src/new.py\n*** End Patch")
    assert (tmp_path / "moved.py").read_bytes() == b"first\r\nchanged\r\n"
    assert not (tmp_path / "existing.py").exists()
    assert not (tmp_path / "src/new.py").exists()


def test_patch_preflights_all_files_and_rejects_ambiguity(tmp_path):
    source = tmp_path / "source.py"
    source.write_text("same\nsame\n", encoding="utf-8")
    tool = ApplyPatchTool(tmp_path)
    with pytest.raises(ValueError, match="ambiguous"):
        tool.execute("*** Begin Patch\n*** Add File: new.py\n+new\n*** Update File: source.py\n@@\n-same\n+other\n*** End Patch")
    assert not (tmp_path / "new.py").exists()
    assert source.read_text() == "same\nsame\n"
    tool.execute("*** Begin Patch\n*** Update File: source.py\n@@\n-same\n+last\n*** End of File\n*** End Patch")
    assert source.read_text() == "same\nlast\n"


def test_patch_anchor_multiple_hunks_and_bom(tmp_path):
    source = tmp_path / "source.py"
    source.write_bytes(b"\xef\xbb\xbfdef first():\r\n    return 1\r\ndef second():\r\n    return 1\r\n")
    ApplyPatchTool(tmp_path).execute(
        "*** Begin Patch\n*** Update File: source.py\n@@ def first():\n"
        "-    return 1\n+    return 2\n def second():\n@@\n"
        "-    return 1\n+    return 3\n*** End of File\n*** End Patch")
    assert source.read_bytes() == b"\xef\xbb\xbfdef first():\r\n    return 2\r\ndef second():\r\n    return 3\r\n"


@pytest.mark.parametrize("patch", [
    "*** Begin Patch\n*** Update File: file\n@@\n+value\n*** End Patch",
    "*** Begin Patch\n*** Add File: file\ninvalid\n*** End Patch",
    "*** Begin Patch\n*** Delete File: file\n+unexpected\n*** End Patch",
    "*** Begin Patch\n*** Update File: file\n*** Move to: .git/config\n@@\n-old\n+new\n*** End Patch",
])
def test_patch_rejects_invalid_format_without_writes(tmp_path, patch):
    source = tmp_path / "file"
    source.write_text("old", encoding="utf-8")
    with pytest.raises(ValueError):
        ApplyPatchTool(tmp_path).execute(patch)
    assert source.read_text() == "old"


@pytest.mark.parametrize("path", ["../outside.py", "/absolute.py", "C:/outside.py", ".git/config",
                                  "nested/../outside.py", "file:stream"])
def test_patch_rejects_unsafe_paths(tmp_path, path):
    with pytest.raises(ValueError):
        ApplyPatchTool(tmp_path).execute(f"*** Begin Patch\n*** Add File: {path}\n+x\n*** End Patch")


def test_patch_refuses_overwrite_and_rolls_back_write_failure(tmp_path, monkeypatch):
    import coding_agent.tools.patch as patch_module

    (tmp_path / "existing").write_bytes(b"original")
    tool = ApplyPatchTool(tmp_path)
    with pytest.raises(ValueError, match="already exists"):
        tool.execute("*** Begin Patch\n*** Add File: existing\n+overwrite\n*** End Patch")
    write = patch_module._atomic_write

    def fail_second(path, content, mode):
        if path.name == "second":
            raise OSError("simulated disk failure")
        return write(path, content, mode)

    monkeypatch.setattr(patch_module, "_atomic_write", fail_second)
    with pytest.raises(RuntimeError, match="rolled back"):
        tool.execute("*** Begin Patch\n*** Update File: existing\n@@\n-original\n+changed\n*** Add File: second\n+new\n*** End Patch")
    assert (tmp_path / "existing").read_bytes() == b"original"
    assert not (tmp_path / "second").exists()


@pytest.mark.skipif(shutil.which("git") is None, reason="requires Git")
def test_git_views_staged_unstaged_and_literal_paths(tmp_path):
    def git(*arguments):
        return subprocess.run(["git", *arguments], cwd=tmp_path, check=True, capture_output=True)

    git("init")
    (tmp_path / "file.txt").write_text("staged\n", encoding="utf-8")
    git("add", "file.txt")
    (tmp_path / "file.txt").write_text("working\n", encoding="utf-8")
    (tmp_path / "untracked.txt").write_text("new", encoding="utf-8")
    assert "AM file.txt" in GitStatusTool(tmp_path).execute()
    assert "?? untracked.txt" in GitStatusTool(tmp_path).execute()
    tool = GitDiffTool(tmp_path)
    assert "+working" in tool.execute()
    assert "+staged" in tool.execute(staged=True)
    assert "file.txt" in tool.execute(stat=True)
    assert tool.execute(path="*.txt") == "(no changes)"
    assert "+working" in tool.execute(path="file.txt")


@pytest.mark.asyncio
async def test_registry_errors_permissions_and_subagent_tools(tmp_path):
    registry = ToolRegistry()
    registry.register_tool(ApplyPatchTool(tmp_path))
    result = await registry.dispatch("apply_patch", {"patch": "invalid"}, tool_use_id="patch-1")
    assert result.error and result.to_dict()["is_error"]
    checker = WorkspaceChecker(tmp_path)
    for name in ("search_code", "code_outline", "git_diff"):
        verdict, _ = await checker.check(name, {"path": "../outside"})
        assert verdict == Verdict.NEEDS_APPROVAL
    verdict, _ = await checker.check("apply_patch", {"patch":
        "*** Begin Patch\n*** Add File: ../outside\n+x\n*** End Patch"})
    assert verdict == Verdict.DENY
    pool = AgentPool(workdir=tmp_path, size=2)
    explorer, worker = pool._specs
    assert {"search_code", "code_outline", "git_status", "git_diff"} <= explorer.tool_map.keys()
    assert "apply_patch" not in explorer.tool_map
    assert "apply_patch" in worker.tool_map
