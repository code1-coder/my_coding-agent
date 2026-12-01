"""Shell 命令执行、输出预览和平台进程树监管。"""

from __future__ import annotations

import asyncio
import codecs
import io
import json
import os
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from pathlib import Path
from typing import Callable

from coding_agent.tools.base import Tool, ToolCancelledError, ToolResult


_SHELL_PREVIEW_BYTES = 4000
# 当前调用的预览回调随异步任务传递，工具参数只能来自既有输入 schema。
_current_shell_output: ContextVar[Callable[[str, str], None] | None] = ContextVar(
    "current_shell_output", default=None,
)


class _WindowsProcessJob:
    """将 Shell 及后代绑定到 Windows Job，父进程退出后仍可统一终止。"""

    def __init__(self, pid: int) -> None:
        import ctypes
        from ctypes import wintypes

        self._api = ctypes.WinDLL("kernel32", use_last_error=True)
        for name, arguments, result in (
            ("CreateJobObjectW", [wintypes.LPVOID, wintypes.LPCWSTR], wintypes.HANDLE),
            ("OpenProcess", [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD], wintypes.HANDLE),
            ("AssignProcessToJobObject", [wintypes.HANDLE, wintypes.HANDLE], wintypes.BOOL),
            ("TerminateJobObject", [wintypes.HANDLE, wintypes.UINT], wintypes.BOOL),
            ("QueryInformationJobObject", [wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID,
                                           wintypes.DWORD, wintypes.LPVOID], wintypes.BOOL),
            ("CloseHandle", [wintypes.HANDLE], wintypes.BOOL),
        ):
            function = getattr(self._api, name)
            function.argtypes = arguments
            function.restype = result
        self._handle = self._api.CreateJobObjectW(None, None)
        if not self._handle:
            raise ctypes.WinError(ctypes.get_last_error())
        process_handle = self._api.OpenProcess(0x0101, False, pid)
        try:
            if not process_handle or not self._api.AssignProcessToJobObject(self._handle, process_handle):
                raise ctypes.WinError(ctypes.get_last_error())
        except OSError:
            self._api.CloseHandle(self._handle)
            self._handle = None
            raise
        finally:
            if process_handle:
                self._api.CloseHandle(process_handle)

    def stop(self) -> None:
        import ctypes

        if self._handle and not self._api.TerminateJobObject(self._handle, 1):
            raise ctypes.WinError(ctypes.get_last_error())

    def close(self) -> None:
        if self._handle:
            self._api.CloseHandle(self._handle)
            self._handle = None

    async def wait(self) -> None:
        import ctypes

        while True:
            accounting = ctypes.create_string_buffer(48)
            if not self._api.QueryInformationJobObject(self._handle, 1, accounting, 48, None):
                raise ctypes.WinError(ctypes.get_last_error())
            if int.from_bytes(accounting.raw[40:44], "little") == 0:
                return
            await asyncio.sleep(0.01)


class BashTool(Tool):
    name = "bash"
    description = "运行 shell 命令，返回退出码、stdout、stderr、耗时、超时、取消和截断状态；非零退出码表示失败。输出共保留最多 50000 字符。"
    input_schema = {
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "要运行的 shell 命令。"},
        },
        "required": ["command"],
    }

    def __init__(self, workdir: Path | str | None = None, timeout_seconds: float = 120) -> None:
        self._workdir = Path(workdir) if workdir else Path.cwd()
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        self._timeout_seconds = timeout_seconds

    def execute(self, command: str) -> ToolResult:
        """同步入口复用同一进程管理逻辑；异步调用方应使用 aexecute。"""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.aexecute(command))
        with ThreadPoolExecutor(max_workers=1) as executor:
            return executor.submit(lambda: asyncio.run(self.aexecute(command))).result()

    async def aexecute(self, command: str) -> ToolResult:
        """取消和超时均终止进程树并等待回收，随后才报告结果。"""
        started = time.perf_counter()
        if not isinstance(command, str) or not command.strip():
            return self._result(started, error="Error: command must be a non-empty string", failure_stage="validation")
        # 阻止明显危险的命令
        dangerous = ["rm -rf /", "sudo", "shutdown", "reboot", "> /dev/"]
        if any(d in command for d in dangerous):
            return self._result(started, error="Error: Dangerous command blocked", failure_stage="blocked")
        if os.name != "nt" and sys.platform != "linux":
            return self._result(started, error="Error: Verified Shell process-tree cleanup requires Linux or Windows",
                                failure_stage="startup")
        if os.name == "nt" and isinstance(asyncio.get_running_loop(), asyncio.SelectorEventLoop):
            # Windows 的 Selector 循环无法创建 asyncio 子进程，命令在此处尚未启动。
            return self._result(started, failure_stage="startup", error=(
                "Error: Windows SelectorEventLoop cannot launch Shell subprocesses. "
                "Restart Uvicorn with --loop asyncio --workers 1 and omit --reload."
            ))

        options = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt"
                   else {"start_new_session": True})
        job = None
        control = None
        tree_status = None

        async def spawn():
            nonlocal job, control
            if os.name == "nt":
                # sys.exit 会把超出有符号 int 范围的退出码改写为 -1。
                child = await asyncio.create_subprocess_exec(
                    sys.executable, "-c",
                    "import ctypes,subprocess,sys; sys.stdin.buffer.read(1); "
                    "exit_code = subprocess.call(sys.argv[1], shell=True); "
                    "ctypes.windll.kernel32.ExitProcess(ctypes.c_uint32(exit_code))", command,
                    cwd=str(self._workdir), stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, **options,
                )
                try:
                    job = _WindowsProcessJob(child.pid)
                except OSError:
                    await self._stop_windows_bootstrap(child)
                    await child.communicate()
                    raise
                child.stdin.write(b"1")
                await child.stdin.drain()
                child.stdin.close()
            else:
                control, peer = socket.socketpair()
                control.setblocking(False)
                try:
                    child = await asyncio.create_subprocess_exec(
                        sys.executable, str(Path(__file__).with_name("_process_supervisor.py")),
                        str(peer.fileno()), command, pass_fds=(peer.fileno(),),
                        cwd=str(self._workdir), stdin=subprocess.DEVNULL,
                        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, **options,
                    )
                finally:
                    peer.close()
            return child

        spawning = asyncio.create_task(spawn())
        process = None
        reading = None
        stdout = bytearray()
        stderr = bytearray()
        output_size = 0
        cancellation_requested = False
        timed_out = False
        cleanup_error: OSError | RuntimeError | None = None
        failure: ToolResult | None = None

        publish_output = _current_shell_output.get()

        async def drain(stream: asyncio.StreamReader, target: bytearray, channel: str) -> None:
            nonlocal output_size
            decoder = (io.IncrementalNewlineDecoder(codecs.getincrementaldecoder("utf-8")(errors="replace"), True)
                       if publish_output is not None else None)
            while chunk := await stream.read(8192):
                if decoder is not None and publish_output is not None:
                    remaining = _SHELL_PREVIEW_BYTES - len(target)
                    preview_ends = len(chunk) >= remaining
                    text = decoder.decode(chunk[:remaining], final=preview_ends)
                    if text:
                        publish_output(channel, text)
                    if preview_ends:
                        decoder = None
                output_size += len(chunk)
                target.extend(chunk[:max(0, 200000 - len(target))])
            if decoder is not None and publish_output is not None:
                text = decoder.decode(b"", final=True)
                if text:
                    publish_output(channel, text)

        async def confirm_tree():
            nonlocal tree_status
            if control is None:
                return
            evidence = bytearray()
            while not evidence.endswith(b"\n"):
                chunk = await asyncio.get_running_loop().sock_recv(control, 4096)
                if not chunk or len(evidence) + len(chunk) > 8192:
                    raise RuntimeError("Shell supervisor exited without process-tree completion evidence")
                evidence.extend(chunk)
            try:
                tree_status = json.loads(evidence)
            except ValueError as exc:
                raise RuntimeError("Invalid Shell supervisor completion evidence") from exc
            if not isinstance(tree_status, dict):
                raise RuntimeError("Invalid Shell supervisor completion evidence")
            if not tree_status.get("tree_stopped"):
                raise RuntimeError(tree_status.get("error", "Shell process-tree cleanup unconfirmed"))
            if type(tree_status.get("exit_code")) is not int:
                raise RuntimeError("Shell supervisor did not report the command exit code")

        async def collect():
            collectors = [asyncio.create_task(coroutine) for coroutine in (
                drain(process.stdout, stdout, "stdout"), drain(process.stderr, stderr, "stderr"), confirm_tree())]
            try:
                await asyncio.gather(*collectors)
            finally:
                for collector in collectors:
                    if not collector.done():
                        collector.cancel()
                await asyncio.gather(*collectors, return_exceptions=True)
            await process.wait()
            if job is not None:
                # Shell exit and pipe EOF do not mean detached descendants have
                # exited. Keep the execution cancellable until the Job is empty;
                # the outer command timeout still covers this wait.
                await job.wait()
            if control is not None and process.returncode != 0:
                raise RuntimeError("Shell supervisor failed after reporting completion")

        async def cleanup():
            nonlocal process, reading
            process = await spawning
            if reading is None:
                reading = asyncio.create_task(collect())
            if job is not None:
                job.stop()
            elif control is not None:
                if tree_status is None:
                    try:
                        control.send(b"stop")
                    except (BrokenPipeError, ConnectionResetError):
                        pass  # collect() must still obtain explicit completion evidence.
            await asyncio.wait_for(asyncio.shield(reading), timeout=6)
            if job is not None:
                await asyncio.wait_for(job.wait(), timeout=5)

        async def finish_cleanup(cleaning: asyncio.Task[None]) -> None:
            nonlocal cancellation_requested
            while True:
                try:
                    await asyncio.shield(cleaning)
                    return
                except asyncio.CancelledError:
                    if cleaning.cancelled():
                        raise
                    # 清理期间可能收到新的停止请求，回收完成后仍需向调用方传播。
                    cancellation_requested = True

        async def release_resources() -> None:
            if reading is not None and not reading.done():
                reading.cancel()
                await asyncio.gather(reading, return_exceptions=True)
            if job is not None:
                try:
                    job.stop()
                    await asyncio.wait_for(job.wait(), timeout=5)
                finally:
                    job.close()

        def result(**status):
            return self._result(started, stdout.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n"),
                                stderr.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n"),
                                output_truncated=output_size > len(stdout) + len(stderr), **status)

        try:
            process = await asyncio.shield(spawning)
            reading = asyncio.create_task(collect())
            await asyncio.wait_for(asyncio.shield(reading), timeout=self._timeout_seconds)
        except (asyncio.CancelledError, TimeoutError) as exc:
            timed_out = isinstance(exc, TimeoutError)
            cancellation_requested = isinstance(exc, asyncio.CancelledError)
            try:
                await finish_cleanup(asyncio.create_task(cleanup()))
            except (OSError, RuntimeError) as exc:
                cleanup_error = exc
        except RuntimeError as exc:
            failure = result(error=f"Error: {exc}", failure_stage="supervision", termination_confirmed=False)
        except OSError as exc:
            failure = result(error=f"Error: {exc}", failure_stage="supervision" if process else "startup",
                             termination_confirmed=False if process else None)
        finally:
            if control is not None:
                control.close()
            if job is not None or (reading is not None and not reading.done()):
                try:
                    await finish_cleanup(asyncio.create_task(release_resources()))
                except (OSError, RuntimeError) as exc:
                    cleanup_error = exc

        if cleanup_error is not None:
            trigger = "cancellation " if cancellation_requested else "timeout " if timed_out else ""
            failure = result(error=f"Error: Command {trigger}cleanup unconfirmed: {cleanup_error}",
                             timed_out=timed_out, failure_stage="cleanup", termination_confirmed=False)
        elif cancellation_requested:
            failure = result(error="Error: Command cancelled; process tree stopped",
                             timed_out=timed_out, cancelled=True, failure_stage="cancelled",
                             termination_confirmed=True)

        if failure is not None:
            if cancellation_requested:
                raise ToolCancelledError(failure) from cleanup_error
            return failure
        if timed_out:
            return result(error=f"Error: Timeout ({self._timeout_seconds:g}s)",
                          timed_out=True, failure_stage="timeout", termination_confirmed=True)

        exit_code = tree_status["exit_code"] if tree_status else process.returncode
        error = f"Error: Command exited with code {exit_code}" if exit_code != 0 else None
        return result(exit_code=exit_code, error=error, failure_stage="nonzero_exit" if error else None,
                      termination_confirmed=True)

    async def _stop_windows_bootstrap(self, process: asyncio.subprocess.Process) -> None:
        """Job 绑定失败时，命令尚未放行；只需终止等待握手的启动进程。"""
        if process.returncode is None:
            process.kill()
        await process.wait()

    def _result(self, started: float, stdout: str = "", stderr: str = "", *,
                exit_code: int | None = None, error: str | None = None, timed_out: bool = False,
                failure_stage: str | None = None, cancelled: bool = False,
                termination_confirmed: bool | None = None,
                output_truncated: bool = False) -> ToolResult:
        """限制输出大小，同时保留执行状态；未正常退出时退出码为空。"""
        truncated = output_truncated or len(stdout) + len(stderr) > 50000
        stdout = stdout[:50000]
        stderr = stderr[:max(0, 50000 - len(stdout))]
        return ToolResult(tool_use_id="", content=(stdout + stderr).strip() or "(no output)", error=error,
                          execution={"exit_code": exit_code, "stdout": stdout, "stderr": stderr,
                                     "duration_ms": round((time.perf_counter() - started) * 1000, 3),
                                     "timed_out": timed_out, "cancelled": cancelled, "truncated": truncated,
                                     "termination_confirmed": termination_confirmed,
                                     "failure_stage": failure_stage})
