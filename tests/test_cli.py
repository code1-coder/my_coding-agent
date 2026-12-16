"""命令行多轮对话与异步资源生命周期的回归测试。"""

import asyncio
import json
import sys
from contextlib import contextmanager
from copy import deepcopy
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from coding_agent.config import Config
from coding_agent.memory import MemoryStore
from coding_agent.providers.base import LLMProvider, ModelRequestError, ProviderResponse, StreamEvent
from coding_agent_cli import main


@pytest.mark.parametrize(("name", "parameters", "expected"), [
    ("read_file", {"path": "src/main.py"}, "> read_file src/main.py"),
    ("read_file", {"path": "中文 空格.py", "start_line": 12, "end_line": 20}, "> read_file 中文 空格.py:12-20"),
    ("read_file", {"path": "a.py", "start_line": 12, "limit": 2}, "> read_file a.py:12-13"),
    ("read_file", {"path": "a.py", "start_line": 12}, "> read_file a.py:12-"),
    ("write_file", {"path": "a.py", "content": "PRIVATE_BODY"}, "> write_file a.py"),
    ("edit_file", {"path": "a.py", "old_text": "PRIVATE_BODY", "new_text": "new"}, "> edit_file a.py"),
    ("code_outline", {"path": "a.py"}, "> code_outline a.py"),
    ("git_diff", {"path": "a.py", "staged": True}, "> git_diff a.py [暂存区]"),
    ("git_diff", {}, "> git_diff ."),
    ("git_diff", {"staged": True}, "> git_diff . [暂存区]"),
    ("glob", {"pattern": "**/*.py"}, "> glob **/*.py"),
    ("search_code", {"path": "src", "pattern": "run", "file_glob": "*.py"},
     '> search_code src  pattern="run"  files="*.py"'),
    ("git_status", {}, "> git_status"),
    ("bash", {"command": "git status --short"}, "> bash git status --short"),
    ("bash", {"command": 'python "中文 空格/script.py"'}, '> bash python "中文 空格/script.py"'),
    ("bash", {"command": "echo first\necho second\r\t\x1b[31m"},
     r"> bash echo first\necho second\r\t\u001b[31m"),
    ("bash", {}, "> bash"),
    ("bash", {"command": None}, "> bash"),
    ("bash", {"command": 123}, "> bash"),
    ("unknown", {"token": "PRIVATE_BODY"}, "> unknown"),
    ("read_file", None, "> read_file"),
])
def test_tool_start_shows_target_without_file_content(capsys, name, parameters, expected):
    main._print_event(main.LoopEvent(type="tool_start", tool_name=name, data={"input": parameters}), color=False)
    output = capsys.readouterr().out
    assert output == "\n" + expected + "\n"
    assert "PRIVATE_BODY" not in output


def test_patch_display_lists_all_operations_without_body(capsys):
    patch = ("*** Begin Patch\n*** Add File: added.py\n+PRIVATE_BODY\n"
             "*** Update File: source.py\n@@\n-old\n+new\n"
             "*** Update File: old.py\n*** Move to: moved.py\n@@\n-old\n+new\n"
             "*** Delete File: deleted.py\n*** End Patch")
    main._print_event(main.LoopEvent(type="tool_start", tool_name="apply_patch", data={"input": {"patch": patch}}))
    output = capsys.readouterr().out
    assert output == ("\n> apply_patch\n  新增 added.py\n  修改 source.py\n"
                      "  移动 old.py → moved.py\n  删除 deleted.py\n")
    assert "PRIVATE_BODY" not in output


@pytest.mark.parametrize("patch", [None, 5, {}, "invalid", "*** Begin Patch\n*** Update File: file\n*** Move to: x\n*** End Patch"])
def test_invalid_patch_display_does_not_raise(capsys, patch):
    main._print_event(main.LoopEvent(type="tool_start", tool_name="apply_patch", data={"input": {"patch": patch}}))
    assert "补丁格式无效，无法提取文件列表" in capsys.readouterr().out


def test_tool_display_escapes_control_characters_and_preserves_path(capsys):
    path = "C:" + chr(92) + "项目" + chr(92) + "file\n\x1b[31m\r\t.txt"
    main._print_event(main.LoopEvent(type="tool_start", tool_name="read_file", data={"input": {"path": path}}), color=False)
    output = capsys.readouterr().out
    assert "C:" + chr(92) + "项目" + chr(92) + "file" in output
    assert r"\n\u001b[31m\r\t.txt" in output
    assert output.count("\n") == 2
    assert "\x1b" not in output


@pytest.mark.parametrize("status, message", [({"is_error": True}, "missing"), ({}, "Error: missing")],
                         ids=["structured", "legacy"])
def test_tool_failure_shows_path_and_escapes_error(capsys, status, message):
    main._print_event(main.LoopEvent(type="tool_done", tool_name="read_file", tool_output=f"{message}\nfile",
                                   data={"input": {"path": "missing.py"}, **status}))
    assert capsys.readouterr().err == f"[工具失败] read_file missing.py: {message}\\nfile\n"


@pytest.mark.parametrize("status", [{"is_error": True}, {}], ids=["structured", "legacy"])
def test_bash_failure_shows_command_and_escapes_error(capsys, status):
    command = 'python "中文 空格/script.py"'
    main._print_event(main.LoopEvent(type="tool_done", tool_name="bash", tool_output="Error: failed\ncommand",
                                   data={"input": {"command": command}, **status}), color=False)
    assert capsys.readouterr().err == f"[工具失败] bash {command}: Error: failed\\ncommand\n"


def test_bash_failure_shows_execution_metadata(capsys):
    main._print_event(main.LoopEvent(
        type="tool_done", tool_name="bash", tool_output="Error: Timeout (0.01s)",
        data={
            "input": {"command": "python -c sleep"},
            "is_error": True,
            "execution": {
                "exit_code": None,
                "duration_ms": 12.5,
                "failure_stage": "timeout",
                "timed_out": True,
                "truncated": True,
            },
        },
    ), color=False)
    output = capsys.readouterr().err
    assert "[耗时: 12.5 ms]" in output
    assert "[阶段: timeout]" in output
    assert "[已超时]" in output
    assert "[输出已截断]" in output


def test_tool_success_does_not_print_file_content(capsys):
    main._print_event(main.LoopEvent(type="tool_done", tool_name="read_file", tool_output="PRIVATE_BODY"))
    captured = capsys.readouterr()
    assert not captured.out and not captured.err


def test_search_fallback_displays_backend_and_incomplete_scope(capsys):
    main._print_event(main.LoopEvent(
        type="tool_done", tool_name="search_code",
        tool_output=json.dumps({"backend": "python_git", "fallback_reason": "rg_unavailable",
                                "truncated": True, "results": [{"text": "PRIVATE_BODY"}]}),
        data={"input": {"path": "src", "pattern": "value"}},
    ), color=False)
    output = capsys.readouterr().out
    assert "[搜索降级] src" in output and "python_git" in output
    assert "范围未完整搜索" in output and "PRIVATE_BODY" not in output


class LoopBoundProvider(LLMProvider):
    """模拟持有连接池的客户端，要求所有请求和关闭操作使用同一事件循环。"""

    def __init__(self, *, fail=False):
        super().__init__(model_id="mock")
        self.owner_loop = None
        self.history = []
        self.closed = False
        self.fail = fail
        self.systems = []
        self.memory_prompts = []
        self.memory_response = lambda prompt: "[]"

    async def create_message(self, messages, tools=None, system="", max_tokens=8000):
        self._check_loop()
        prompt = messages[0]["content"]
        self.memory_prompts.append(prompt)
        return ProviderResponse(
            content=[{"type": "text", "text": self.memory_response(prompt)}],
            stop_reason="end_turn",
        )

    def _check_loop(self):
        current = asyncio.get_running_loop()
        if self.owner_loop is None:
            self.owner_loop = current
        assert current is self.owner_loop, "对话跨轮次切换了事件循环"
        assert not self.owner_loop.is_closed()

    async def stream_message(self, messages, tools=None, system="", max_tokens=8000):
        self._check_loop()
        self.systems.append(system)
        self.history.append(deepcopy(messages))
        if self.fail:
            raise ModelRequestError("模拟请求失败")
        text = "我叫李华。"
        yield StreamEvent(type="text_delta", text=text)
        yield StreamEvent(
            type="done",
            response=ProviderResponse(
                content=[{"type": "text", "text": text}], stop_reason="end_turn"
            ),
        )

    async def aclose(self):
        if self.owner_loop is not None:
            assert asyncio.get_running_loop() is self.owner_loop
        self.closed = True


@pytest.fixture
def provider(monkeypatch, tmp_path):
    fake = LoopBoundProvider()
    monkeypatch.setattr(
        main, "load_config", lambda _: Config(model_id="mock", workdir=str(tmp_path))
    )
    monkeypatch.setattr(main, "_build_provider", lambda _: fake)
    return fake


class OutputModeRunner(CliRunner):
    def __init__(self, *, tty):
        super().__init__()
        self.tty = tty

    @contextmanager
    def isolation(self, *args, **kwargs):
        with super().isolation(*args, **kwargs) as streams:
            with patch.object(sys.stdout, "isatty", return_value=self.tty):
                yield streams


@pytest.mark.parametrize("command", ["run", "chat"])
@pytest.mark.parametrize("tty", [False, True], ids=["redirected", "terminal"])
@pytest.mark.parametrize("blank", [False, True], ids=["replaced", "blank"])
def test_cli_replaces_streamed_draft_and_keeps_confirmed_output(tmp_path, monkeypatch, command, tty, blank):
    from test_runtime import ScriptedProvider, text_response, tool_response

    (tmp_path / "sample.txt").write_text("sample", encoding="utf-8")
    first = tool_response("read_file", {"path": "sample.txt"})
    first.content.insert(0, {"type": "text", "text": "已确认的前序正文\n"})
    final = "  def verified():\n      return 1\n"
    supplement = "正式补答\n    保留缩进"
    provider = ScriptedProvider([first, text_response(" \n" if blank else final), text_response(supplement)])

    async def stream(*args, **kwargs):
        response = await provider.create_message(*args, **kwargs)
        delta = response.text if response.stop_reason == "tool_use" else "待撤回的旧草稿\n    旧代码\n"
        yield StreamEvent(type="text_delta", text=delta)
        yield StreamEvent(type="done", response=response)

    monkeypatch.setattr(provider, "stream_message", stream)
    monkeypatch.setattr(main, "load_config", lambda _: Config(workdir=str(tmp_path)))
    monkeypatch.setattr(main, "_build_provider", lambda _: provider)
    args = ["run", "检查文件"] if command == "run" else ["chat"]
    result = OutputModeRunner(tty=tty).invoke(main.cli, args, input="检查文件\nexit\n", color=False)

    assert result.exit_code == 0, result.exception
    assert "待撤回的旧草稿" not in result.output
    assert "旧代码" not in result.output
    assert result.stdout.count("已确认的前序正文") == 1
    text = "\n\n" + supplement if blank else final
    expected = "已确认的前序正文\n\n> read_file sample.txt\n" + text + ("\n" if blank else "")
    if command == "run":
        assert result.stdout == expected
    else:
        assert expected in result.stdout
    assert len([call for call in provider.calls if call["tools"] == []]) == int(blank)


def test_cli_discards_truncated_draft_before_regeneration(tmp_path, monkeypatch):
    from test_runtime import ScriptedProvider, text_response

    provider = ScriptedProvider([
        text_response("将被丢弃的截断正文", reason="max_tokens"),
        text_response("重生成正文\n"),
    ])
    monkeypatch.setattr(main, "load_config", lambda _: Config(workdir=str(tmp_path)))
    monkeypatch.setattr(main, "_build_provider", lambda _: provider)

    result = CliRunner().invoke(main.cli, ["run", "检查"])

    assert result.exit_code == 0, result.exception
    assert "将被丢弃的截断正文" not in result.output
    assert result.stdout == "重生成正文\n"
    assert "输出达到上限，正在重新生成" in result.stderr


@pytest.mark.parametrize("args, commands", [(["chat"], "/analyze 只解释入口\nexit\n"),
                                           (["run", "--analysis", "只解释入口"], None)])
def test_cli_static_analysis_uses_shared_checkpoints(tmp_path, monkeypatch, args, commands):
    from test_runtime import ScriptedProvider, text_response, tool_response

    provider = ScriptedProvider([
        tool_response("analysis_checkpoint", {"action": "record", "dimension": "usage", "blocked": True,
                                             "finding": "没有找到入口。"}, "record"),
        tool_response("analysis_checkpoint", {"action": "finish"}, "finish"),
        text_response(),
    ])
    monkeypatch.setattr(main, "load_config", lambda _: Config(workdir=str(tmp_path)))
    monkeypatch.setattr(main, "_build_provider", lambda _: provider)
    result = CliRunner().invoke(main.cli, args, input=commands)
    assert result.exit_code == 0, result.exception
    assert "[分析检查点]" in result.output
    assert "分析部分交付" in result.output and "没有找到入口" in result.output
    assert not list((tmp_path / ".memory").iterdir())


@pytest.mark.parametrize("args, commands", [
    (["run", "--analysis", "检查职责、调用关系、入口用法和生命周期"], None),
    (["chat"], "/analyze --dimensions role 检查职责\nexit\n"),
    (["run", "--analysis", "--analysis-dimension", "role", "检查职责"], None),
])
def test_cli_analysis_scope_is_set_by_user(tmp_path, monkeypatch, args, commands):
    from test_runtime import single_role_analysis_provider

    (tmp_path / "entry.py").write_text("def start(): pass\n", encoding="utf-8")
    monkeypatch.setattr(main, "load_config", lambda _: Config(workdir=str(tmp_path)))
    monkeypatch.setattr(main, "_build_provider", lambda _: single_role_analysis_provider())
    result = CliRunner().invoke(main.cli, args, input=commands)

    assert result.exit_code == 0, result.exception
    assert "模型不能更改必查维度" in result.output
    explicit = commands is not None or "--analysis-dimension" in args
    assert ("分析完成" if explicit else "分析部分交付") in result.output
    assert "提供入口函数" in result.output
    assert ("调用关系：未确认" in result.output) == (not explicit)


def test_cli_rejects_invalid_dimensions_before_model_call(provider):
    runner = CliRunner()
    result = runner.invoke(main.cli, ["run", "--analysis-dimension", "role", "检查职责"])
    assert result.exit_code == 2
    assert "只有静态分析模式可以选择分析维度" in result.output
    result = runner.invoke(main.cli, ["chat"], input="/analyze --dimensions role,role 检查职责\nexit\n")
    assert result.exit_code == 0
    assert "不重复的分析维度" in result.output
    assert not provider.history


def test_chat_preserves_loop_and_history_across_turns(provider):
    result = CliRunner().invoke(
        main.cli, ["chat"], input="你记住你叫李华\n你叫什么？\nexit\n"
    )
    assert result.exit_code == 0, result.exception
    assert result.output.count("我叫李华。") == 2
    assert [msg["role"] for msg in provider.history[1]] == [
        "user", "assistant", "user"
    ]
    assert provider.history[1][0]["content"] == "你记住你叫李华"
    assert provider.history[1][1]["content"][0]["text"] == "我叫李华。"
    assert provider.closed
    assert provider.owner_loop.is_closed()


def test_chat_completes_approved_external_file_read(tmp_path, monkeypatch):
    from test_runtime import ScriptedProvider, text_response, tool_response

    external_file = tmp_path.parent / f"{tmp_path.name}-outside.md"
    external_file.write_text("外部文件内容", encoding="utf-8")
    provider = ScriptedProvider([
        tool_response("read_file", {"path": str(external_file)}, "external-read"),
        text_response("已查看外部文件"),
    ])
    cfg = Config(workdir=str(tmp_path))
    approvals = []
    monkeypatch.setattr(main, "load_config", lambda _: cfg)
    monkeypatch.setattr(main, "_build_provider", lambda _: provider)
    monkeypatch.setattr(main.click, "confirm", lambda *args, **kwargs: approvals.append(True) or True)

    result = CliRunner().invoke(main.cli, ["chat"], input="查看外部文件\nexit\n")

    assert result.exit_code == 0, result.exception
    assert len(approvals) == 1
    assert "已查看外部文件" in result.output
    assert "[工具失败]" not in result.output
    assert "仍在等待" not in result.output
    assert provider.closed


def test_chat_searches_external_directory_after_terminal_confirmation(tmp_path, monkeypatch):
    from test_runtime import ScriptedProvider, text_response, tool_response

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    directory = tmp_path / "外部 文档"
    directory.mkdir()
    source = directory / "report.md"
    source.write_text("before\n4.7 search approval\n", encoding="utf-8")
    observed_results = []

    def respond(messages, _tools, _system):
        if len(messages) == 1:
            return tool_response("search_code", {"pattern": "4.7", "path": str(directory)})
        result = messages[-1]["content"][0]
        assert not result.get("is_error"), result
        observed_results.append(json.loads(result["content"]))
        return text_response("已找到批准目录中的第 2 行")

    provider = ScriptedProvider(handler=respond)
    monkeypatch.setattr(main, "load_config", lambda _: Config(workdir=str(workspace)))
    monkeypatch.setattr(main, "_build_provider", lambda _: provider)
    result = CliRunner().invoke(main.cli, ["chat"], input="搜索外部目录\ny\nexit\n")
    assert result.exit_code == 0, result.exception
    assert result.output.count("允许执行？") == 1
    assert "[工具失败]" not in result.output
    assert "已找到批准目录中的第 2 行" in result.output
    assert observed_results[0]["results"][0]["path"] == source.as_posix()
    assert observed_results[0]["results"][0]["line"] == 2
    assert provider.closed


@pytest.mark.parametrize("exit_code", [0, 7])
def test_cli_uses_real_shell_exit_status_for_error_prefixed_output(tmp_path, monkeypatch, exit_code):
    from test_runtime import ScriptedProvider, text_response, tool_response

    command = f'"{sys.executable}" -c "import sys; print(\'Error: diagnostic\'); sys.exit({exit_code})"'
    provider = ScriptedProvider([
        tool_response("bash", {"command": command}),
        text_response("命令已执行。"),
    ])
    monkeypatch.setattr(main, "load_config", lambda _: Config(workdir=str(tmp_path)))
    monkeypatch.setattr(main, "_build_provider", lambda _: provider)

    result = CliRunner().invoke(main.cli, ["run", "执行命令并报告结果"])

    assert result.exit_code == 0, result.exception
    tool_result = provider.calls[1]["messages"][-1]["content"][0]
    execution = json.loads(tool_result["content"])
    assert execution["exit_code"] == exit_code
    assert execution["stdout"].strip() == "Error: diagnostic"
    assert tool_result.get("is_error", False) is (exit_code != 0)
    if exit_code == 0:
        assert "[bash 完成] 退出码: 0" in result.stdout
        assert "[工具失败]" not in result.stderr
    else:
        assert "[工具失败] bash" in result.stderr
        assert "[退出码: 7]" in result.stderr
        assert "[bash 完成]" not in result.stdout


@pytest.mark.parametrize("enabled", [False, True])
def test_cli_shell_output_preview_is_opt_in_and_escapes_controls(tmp_path, monkeypatch, enabled):
    from test_runtime import ScriptedProvider, text_response, tool_response

    script = tmp_path / "preview.py"
    script.write_text("import sys\nprint('sample\\x1b[31m', file=sys.stderr)\n", encoding="utf-8")
    command = f'"{sys.executable}" "{script}"'
    provider = ScriptedProvider([tool_response("bash", {"command": command}), text_response("完成")])
    monkeypatch.setattr(main, "load_config", lambda _: Config(workdir=str(tmp_path)))
    monkeypatch.setattr(main, "_build_provider", lambda _: provider)
    args = ["--shell-output"] if enabled else []

    result = CliRunner().invoke(main.cli, [*args, "run", "执行测试命令"])

    assert result.exit_code == 0, result.exception
    assert "[bash 完成] 退出码: 0" in result.stdout
    assert "sample" not in result.stdout
    assert (r"stderr] sample\u001b[31m\n" in result.stderr) is enabled
    assert "\x1b" not in result.stderr


@pytest.mark.parametrize("mode", ["run", "chat", "limit"])
def test_cli_delivers_result_after_real_file_write(tmp_path, monkeypatch, mode):
    from test_runtime import ScriptedProvider, text_response, tool_response

    provider = ScriptedProvider([
        tool_response("write_file", {"path": "result.txt", "content": "verified"}),
        *([] if mode == "limit" else [text_response("")]),
        text_response("已写入 result.txt，内容为 verified。"),
    ])
    cfg = Config(workdir=str(tmp_path), max_iterations=1 if mode == "limit" else 50)
    monkeypatch.setattr(main, "load_config", lambda _: cfg)
    monkeypatch.setattr(main, "_build_provider", lambda _: provider)
    arguments = ["chat"] if mode == "chat" else ["run", "写入 result.txt 并报告结果"]
    result = CliRunner().invoke(main.cli, arguments, input="写入 result.txt 并报告结果\nexit\n")
    assert result.exit_code == 0, result.exception
    assert (tmp_path / "result.txt").read_text(encoding="utf-8") == "verified"
    assert result.output.count("已写入 result.txt，内容为 verified。") == 1
    summary_calls = [call for call in provider.calls if call["tools"] == []]
    assert len(summary_calls) == 1
    assert "Wrote" in str(summary_calls[0]["messages"])
    if mode == "limit":
        assert "轮次上限" in result.output
        assert "[部分交付]" in result.stderr
    assert provider.closed


@pytest.mark.parametrize(("mode", "exit_code"), [("default", 0), ("strict", 3), ("chat", 0), ("complete", 0)])
def test_cli_reports_partial_delivery_at_iteration_limit(tmp_path, monkeypatch, mode, exit_code):
    from test_runtime import ScriptedProvider, text_response, tool_response

    complete = mode == "complete"
    provider = ScriptedProvider([
        tool_response("write_file", {"path": "first.txt", "content": "verified"}),
        (tool_response("write_file", {"path": "second.txt", "content": "verified"}, "write-2") if complete
         else tool_response("read_file", {"path": "first.txt"}, "read-1")),
        text_response("已执行文件任务。"),
    ])
    monkeypatch.setattr(main, "load_config", lambda _: Config(workdir=str(tmp_path), max_iterations=3 if complete else 2))
    monkeypatch.setattr(main, "_build_provider", lambda _: provider)
    prompt = "写入并核对两份文件"
    args = ["chat"] if mode == "chat" else ["run", *(["--strict-exit"] if mode != "default" else []), prompt]
    result = CliRunner().invoke(main.cli, args, input=f"{prompt}\nexit\n")

    assert result.exit_code == exit_code, result.exception
    assert (tmp_path / "first.txt").is_file()
    assert (tmp_path / "second.txt").is_file() is complete
    assert ("[部分交付]" in result.stderr) is not complete
    if not complete:
        assert "轮次 2/2，工具批次 2，成功 2，失败 0，终止未确认 0" in result.stderr
        assert result.stderr.count("接近本轮执行轮次上限") == 1


def test_chat_continues_partial_delivery_with_fresh_budget(tmp_path, monkeypatch):
    from test_runtime import ScriptedProvider, text_response, tool_response

    (tmp_path / "source.txt").write_text("需要保留的证据", encoding="utf-8")
    provider = ScriptedProvider([
        tool_response("read_file", {"path": "source.txt"}),
        text_response("已找到证据，解释仍待完成。"),
        text_response("已根据证据补齐解释。"),
    ])
    monkeypatch.setattr(main, "load_config", lambda _: Config(workdir=str(tmp_path), max_iterations=1))
    monkeypatch.setattr(main, "_build_provider", lambda _: provider)
    result = CliRunner().invoke(main.cli, ["chat"], input="读取源文件并解释\n/retry\nexit\n")

    assert result.exit_code == 0, result.exception
    assert "输入 /retry 继续处理待查事项" in result.stderr
    assert "已根据证据补齐解释" in result.stdout
    resumed = [call for call in provider.calls if call["tools"]][-1]
    assert "需要保留的证据" in str(resumed["messages"])
    assert "解释仍待完成" in str(resumed["messages"])


@pytest.mark.parametrize("user_input", ["q\n", "exit\n", ""])
def test_chat_closes_provider_on_quit_or_eof(provider, user_input):
    result = CliRunner().invoke(main.cli, ["chat"], input=user_input)
    assert result.exit_code == 0, result.exception
    assert provider.closed
    assert provider.history == []


def test_chat_closes_provider_on_request_failure(provider):
    provider.fail = True
    result = CliRunner().invoke(main.cli, ["chat"], input="你好\n")
    assert result.exit_code == 0, result.exception
    assert "模拟请求失败" in result.output
    assert "会话已保留" in result.output
    assert provider.closed
    assert provider.owner_loop.is_closed()


def test_run_exits_nonzero_after_model_request_failure(provider):
    provider.fail = True
    result = CliRunner().invoke(main.cli, ["run", "执行任务"])
    assert result.exit_code == 1
    assert "模型请求失败" in result.output
    assert "模拟请求失败" in result.output
    assert "Traceback" not in result.output
    assert provider.closed


def test_chat_survives_exhausted_connection_failure(provider, monkeypatch):
    import httpx
    import openai
    from unittest.mock import AsyncMock

    monkeypatch.setattr("coding_agent.context.recovery.asyncio.sleep", AsyncMock())
    original = provider.stream_message
    attempts = []

    async def interrupted(*args, **kwargs):
        attempts.append(1)
        if len(attempts) <= 5:
            raise openai.APIConnectionError(request=httpx.Request("POST", "https://example.invalid"))
        async for event in original(*args, **kwargs):
            yield event

    monkeypatch.setattr(provider, "stream_message", interrupted)
    result = CliRunner().invoke(main.cli, ["chat"], input="你好\n/retry\nexit\n")
    assert result.exit_code == 0, result.exception
    assert "5 次尝试" in result.output and "会话已保留" in result.output
    assert "我叫李华。" in result.output
    assert len(attempts) == 6 and provider.closed


@pytest.mark.parametrize("command", ["chat", "run"])
@pytest.mark.parametrize("tty", [False, True], ids=["redirected", "terminal"])
def test_cli_reports_partial_stream_failure_without_replay(provider, monkeypatch, command, tty):
    import httpx
    import openai

    attempts = []

    async def interrupted(*args, **kwargs):
        attempts.append(1)
        yield StreamEvent(type="text_delta", text="已输出部分回复")
        raise openai.APIConnectionError(request=httpx.Request("POST", "https://example.invalid"))

    monkeypatch.setattr(provider, "stream_message", interrupted)
    arguments = ["chat"] if command == "chat" else ["run", "你好"]
    result = OutputModeRunner(tty=tty).invoke(main.cli, arguments, input="你好\nexit\n")
    assert result.exit_code == (0 if command == "chat" else 1)
    assert result.output.count("已输出部分回复") == 1
    assert "已输出部分回复" in result.stdout
    assert "未自动重放" in result.stderr and "Traceback" not in result.output
    assert len(attempts) == 1 and provider.closed


def test_chat_closes_provider_on_keyboard_interrupt(provider, monkeypatch):
    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(main.click, "prompt", interrupt)
    result = CliRunner().invoke(main.cli, ["chat"])
    assert result.exit_code == 1
    assert provider.closed


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["openai_compat", "anthropic"])
async def test_provider_closes_sdk_client(backend):
    """两个真实后端均应关闭各自的 SDK 客户端，无需联网。"""
    from coding_agent.providers import AnthropicProvider, OpenAICompatProvider

    provider_cls = {
        "openai_compat": OpenAICompatProvider,
        "anthropic": AnthropicProvider,
    }[backend]
    provider = provider_cls(api_key="test-key")
    try:
        assert not provider._client.is_closed()
    finally:
        await provider.aclose()
    assert provider._client.is_closed()


def _name_memory(name):
    return json.dumps([{
        "name": "assistant-name",
        "type": "feedback",
        "description": f"用户指定助手名为{name}",
        "body": f"用户要求助手记住自己叫{name}，今后使用这个名字。",
    }], ensure_ascii=False)


def test_chat_saves_memory_and_loads_it_in_new_session(provider, tmp_path, monkeypatch):
    provider.memory_response = lambda _: _name_memory("李华")
    first = CliRunner().invoke(main.cli, ["chat"], input="记住你叫李华\nexit\n")
    assert first.exit_code == 0, first.exception
    store = MemoryStore(workdir=tmp_path)
    assert "李华" in store.read_index()
    assert "李华" in store.read_file("assistant-name.md")
    assert "[记忆] 已保存 1 条" in first.output

    # 新客户端和新事件循环模拟退出后重新启动，而非复用内存中的历史。
    fresh = LoopBoundProvider()
    fresh.memory_response = lambda prompt: "[0]" if "JSON 整数数组" in prompt else "[]"
    monkeypatch.setattr(main, "_build_provider", lambda _: fresh)
    second = CliRunner().invoke(main.cli, ["chat"], input="你叫什么？\nexit\n")
    assert second.exit_code == 0, second.exception
    assert "李华" in fresh.systems[0]
    assert "<relevant_memories>" in fresh.systems[0]
    assert len(fresh.history[0]) == 1
    assert fresh.history[0][0]["content"] == "你叫什么？"
    assert store.file_count == 1
    assert fresh.closed


def test_chat_updates_memory_from_latest_turn_only(provider, tmp_path):
    def summarize(prompt):
        if "JSON 整数数组" in prompt:
            return "[0]"
        dialogue = prompt.split("对话:\n", 1)[1]
        return _name_memory("小明" if "改叫小明" in dialogue else "李华")

    provider.memory_response = summarize
    result = CliRunner().invoke(
        main.cli, ["chat"], input="记住你叫李华\n记住你现在改叫小明\nexit\n"
    )
    assert result.exit_code == 0, result.exception
    store = MemoryStore(workdir=tmp_path)
    assert store.file_count == 1
    assert "小明" in store.read_index()
    assert "李华" not in store.read_file("assistant-name.md")
    assert "李华" in provider.systems[1]
    extraction_prompts = [p for p in provider.memory_prompts if "已有记忆:" in p]
    latest_dialogue = extraction_prompts[-1].split("对话:\n", 1)[1]
    assert "改叫小明" in latest_dialogue
    assert "记住你叫李华" not in latest_dialogue


@pytest.mark.parametrize("response", ["[]", "这不是 JSON", '[null, 3, "bad", []]'])
def test_chat_handles_empty_or_invalid_memory_output(provider, tmp_path, response):
    provider.memory_response = lambda _: response
    result = CliRunner().invoke(main.cli, ["chat"], input="你好\nexit\n")
    assert result.exit_code == 0, result.exception
    assert MemoryStore(workdir=tmp_path).file_count == 0
    assert "[记忆] 已保存" not in result.output


def test_chat_reports_memory_write_failure(provider, monkeypatch):
    provider.memory_response = lambda _: _name_memory("李华")

    def fail_write(self, name, mem_type, description, body):
        raise PermissionError("记忆目录只读")

    monkeypatch.setattr(MemoryStore, "write_file", fail_write)
    result = CliRunner().invoke(main.cli, ["chat"], input="你好\nexit\n")
    assert result.exit_code == 0, result.exception
    assert "[记忆] 写入失败" in result.output
    assert provider.closed


def test_cli_run_also_persists_memory(provider, tmp_path):
    provider.memory_response = lambda _: _name_memory("李华")
    result = CliRunner().invoke(main.cli, ["run", "记住你叫李华"])
    assert result.exit_code == 0, result.exception
    assert "[记忆] 已保存 1 条" in result.output
    assert "李华" in MemoryStore(workdir=tmp_path).read_index()
    assert provider.closed


@pytest.mark.asyncio
async def test_terminal_input_can_be_cancelled_without_waiting_for_stdin():
    import threading

    release = threading.Event()
    task = asyncio.create_task(main._read_terminal(release.wait))
    await asyncio.sleep(0)
    task.cancel()
    try:
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=1)
    finally:
        release.set()
