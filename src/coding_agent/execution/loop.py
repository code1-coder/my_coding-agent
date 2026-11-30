"""
Agent 主循环 —— 编码智能体的核心大脑。

核心能力：

* **async** —— 所有 LLM 调用都是异步的，工具通过 :func:`asyncio.gather` 并发执行。
* **SSE 流式输出** —— 文本增量实时逐字产出，方便 CLI 逐字符打印。
* **工具并发执行** —— 当模型一次请求多个工具时，它们同时运行。
* **停止原因检查** —— 仅在 ``stop_reason == "tool_use"`` 时继续调用工具，
  其他停止原因结束当前循环。

用法::

    from coding_agent.execution import AgentLoop
    from coding_agent.providers import AnthropicProvider
    from coding_agent.tools import BUILTIN_TOOLS

    provider = AnthropicProvider(model_id="claude-sonnet-5")
    loop = AgentLoop(provider=provider, tools=BUILTIN_TOOLS)

    messages = [{"role": "user", "content": "List Python files"}]
    async for event in loop.run(messages):
        if event.type == "text_delta":
            print(event.text, end="", flush=True)
        elif event.type == "tool_start":
            print(f"\\n[{event.tool_name}] ", end="")
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import uuid
from collections.abc import Iterable
from contextlib import aclosing
from dataclasses import dataclass, field
from functools import partial
from typing import Any, AsyncIterator, Callable

from coding_agent.providers.base import LLMProvider, ProviderResponse
from coding_agent.tools.base import Tool, ToolCancelledError, ToolResult, tool_result
from coding_agent.tools.builtin import _current_shell_output
from coding_agent.tools.registry import ToolRegistry
from coding_agent.hooks.bus import Event, EventBus, EventType
from coding_agent.security.permission import PermissionPipeline, Verdict
from coding_agent.context.compaction import CompactionPipeline
from coding_agent.context.recovery import (
    DEFAULT_MODEL_ATTEMPTS, RecoveryManager, RecoveryState, is_model_request_failure,
)
from coding_agent.providers.base import ModelRequestError, RecoverableModelRequestError, StreamEvent

from .analysis import (
    ANALYSIS_DIMENSION_IDS as ANALYSIS_DIMENSION_IDS,
    ANALYSIS_MAX_RESULT_CHARS,
    ANALYSIS_READ_TOOLS,
    AnalysisEvidence as AnalysisEvidence,
    AnalysisProgress,
    resolve_analysis_dimensions as resolve_analysis_dimensions,
)
from .events import LoopEvent
from .model_request import ModelRequest
from .turn_budget import RequestPhase, ToolCounts, TurnBudget, maintenance_budget

logger = logging.getLogger(__name__)
_MAX_NO_PROGRESS_READ_ROUNDS = 3
_MAX_REPEATED_TOOL_FAILURES = 3
_ToolCallKey = tuple[str, str]
_ToolErrorKey = tuple[str, int | None] | str


@dataclass
class _ShellExecution:
    task: asyncio.Task | None = None
    stop_requested: bool = False
    finished: bool = False


class ShellExecutions:
    """仅跟踪当前对话轮次的 Shell 执行，句柄不能跨轮次复用。"""

    def __init__(self) -> None:
        self._active: dict[str, _ShellExecution] = {}

    def request_stop(self, execution_id: str) -> bool:
        execution = self._active.get(execution_id)
        if execution is None or execution.finished:
            return False
        if not execution.stop_requested:
            execution.stop_requested = True
            if execution.task is not None:
                execution.task.cancel()
        return True


@dataclass
class TurnProgress:
    recovery: RecoveryState
    turn_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    iteration: int = 0
    tool_outcomes: dict[tuple[str, str, bool], int] = field(default_factory=dict)
    tool_failure_streaks: dict[_ToolCallKey, dict[_ToolErrorKey, int]] = field(default_factory=dict)
    no_progress_read_rounds: int = 0
    uncertain_tools: bool = False
    analysis: AnalysisProgress | None = None
    budget: TurnBudget = field(default_factory=TurnBudget)


class AgentLoop:
    """编排智能体循环：LLM → 工具 → LLM → … 。

    实例很轻量 —— 每个对话轮次都可以新建一个。
    """

    def __init__(
        self,
        provider: LLMProvider,
        tools: list[Tool],
        system_prompt: str = "",
        max_tokens: int = 8000,
        max_iterations: int = 50,
        registry: ToolRegistry | None = None,
        event_bus: EventBus | None = None,
        event_context: dict[str, Any] | None = None,
        permissions: PermissionPipeline | None = None,
        compaction: CompactionPipeline | None = None,
        recovery: RecoveryManager | None = None,
        agent_name: str = "lead",
        provider_for_model: Callable[[str], LLMProvider] | None = None,
        model_timeout: float = 900.0,
        model_connect_timeout: float = 20.0,
        model_idle_timeout: float = 120.0,
        final_answer_timeout: float = 30.0,
        progress_interval: float = 10.0,
        model_max_attempts: int = DEFAULT_MODEL_ATTEMPTS,
        shell_output: bool = False,
        shell_executions: ShellExecutions | None = None,
    ) -> None:
        self.provider = provider
        self.system_prompt = system_prompt
        self.max_tokens = max_tokens
        self.max_iterations = max_iterations
        self.registry = registry if registry is not None else ToolRegistry()
        for tool in tools:
            self.registry.register_tool(tool)
        self.event_bus = event_bus if event_bus is not None else EventBus()
        self.event_context = event_context if event_context is not None else {}
        self.permissions = permissions
        self.compaction = compaction
        self.recovery = recovery
        self.recovery_state = RecoveryState(current_model=provider.model_id)
        self.agent_name = agent_name
        self.provider_for_model = provider_for_model
        self.model_timeout = model_timeout
        self.model_connect_timeout = model_connect_timeout
        self.model_idle_timeout = model_idle_timeout
        self.final_answer_timeout = final_answer_timeout
        self.progress_interval = progress_interval
        self.model_max_attempts = model_max_attempts
        self.shell_output = shell_output
        self.shell_executions = shell_executions

    # ── 公共 API ──────────────────────────────────────────

    async def run(
        self, messages: list[dict[str, Any]], *, stream: bool = True, resume: TurnProgress | None = None,
        analysis: AnalysisProgress | None = None, budget: TurnBudget | None = None,
    ) -> AsyncIterator[LoopEvent]:
        """执行本轮循环，并在取消或中断时修复尚未配对的工具结果。"""
        try:
            async with aclosing(self._run_impl(messages, stream=stream, resume=resume,
                                               analysis=analysis, budget=budget)) as events:
                async for event in events:
                    if event.type == "done":
                        event.data["budget"] = self.progress.budget.snapshot(self.max_iterations)
                    yield event
        finally:
            if messages and messages[-1].get("role") == "assistant":
                content = messages[-1].get("content", [])
                pending = [b for b in content if isinstance(b, dict) and b.get("type") == "tool_use"] if isinstance(content, list) else []
                if pending:
                    messages.append({"role": "user", "content": [
                        tool_result(block["id"], error="本轮请求已中断，工具结果不可用。")
                        for block in pending
                    ]})

    async def _run_impl(
        self,
        messages: list[dict[str, Any]],
        *,
        stream: bool = True,
        resume: TurnProgress | None = None,
        analysis: AnalysisProgress | None = None,
        budget: TurnBudget | None = None,
    ) -> AsyncIterator[LoopEvent]:
        """执行智能体循环。

        参数：
            messages: 对话历史（**原地修改**）。初始列表至少应包含
                       用户的起始消息。
            stream: 为 True 时，文本会实时产出（SSE 风格）。

        逐项产出：
            :class:`LoopEvent` 项，包括文本增量和最终的 ``done`` 事件。

        每轮先把模型响应追加到 messages，再并发执行请求的工具，并将
        工具结果作为用户消息写回。仅工具调用会触发下一轮；达到
        max_iterations 后也会产出 done，以防模型持续调用工具。
        """
        self.progress = progress = resume or TurnProgress(
            RecoveryState(current_model=self.provider.model_id), analysis=analysis, budget=budget or TurnBudget(),
        )
        budget = progress.budget
        analysis = progress.analysis
        if analysis is not None:
            analysis.register(self.registry)
        self.request_failure: RecoverableModelRequestError | None = None
        self.resuming_request = resume is not None
        self.recovery_state = progress.recovery
        if analysis is not None and resume is not None:
            async with aclosing(self.wait_events(
                analysis.revalidate(self._prepare_analysis_source_check), "复核分析证据",
            )) as events:
                async for event in events:
                    yield event
        text = ""
        tool_outcomes = progress.tool_outcomes
        failure_details: tuple[str, str, str] | None = None
        for iteration in range(progress.iteration, self.max_iterations):
            progress.iteration = iteration
            remaining = self.max_iterations - iteration
            if remaining <= max(1, self.max_iterations // 5) and not budget.warning_sent:
                budget.warning_sent = True
                yield LoopEvent(type="iteration_budget_warning", text=(
                    f"接近本轮执行轮次上限，已用 {iteration}/{self.max_iterations} 轮，剩余 {remaining} 轮。"
                ), data={"iterations_used": iteration, "iteration_limit": self.max_iterations,
                         "iterations_remaining": remaining})
            budget.iterations_used = iteration + 1
            if self.compaction is not None and resume is None:
                async with aclosing(self.wait_events(
                    self.compaction.run(messages), "整理工具输出和压缩上下文", budget=budget,
                )) as events:
                    async for event in events:
                        yield event
            resume = None
            response = None
            prefix = text
            try:
                async with aclosing(self._model_events(messages, stream)) as events:
                    async for ev in events:
                        if ev.type == "text_delta" and analysis is None:
                            text += ev.text
                            yield LoopEvent(type="text_delta", text=ev.text)
                        elif ev.type == "text_reset" and analysis is None:
                            text = prefix + ev.text
                            yield LoopEvent(type="text_reset", text=text, data=ev.data)
                        elif ev.type == "done":
                            response = ev.response
                        elif ev.type == "warning":
                            yield ev
            except Exception as exc:
                if not is_model_request_failure(exc):
                    raise
                if isinstance(exc, RecoverableModelRequestError):
                    self.request_failure = exc
                delivery = self._request_failure_delivery(exc, tool_outcomes, progress.uncertain_tools)
                if analysis is not None:
                    # 失败交付不复读源码或等待审批，续接时再复核原检查点。
                    delivery += "\n\n本轮分析检查点：\n" + analysis.summary(pending_review=True)
                history_text = (f"模型中断前的未完成输出：\n{text}\n\n" if text else "") + delivery
                messages.append({"role": "assistant", "content": [{"type": "text", "text": history_text}]})
                yield LoopEvent(type="error", text=delivery, data={
                    "failed": True, "failure_type": type(exc).__name__,
                    "delivery_status": "failed", "budget": budget.snapshot(self.max_iterations),
                    "partial_output": bool(text), **self.request_details,
                    "error_category": getattr(exc, "category", "request"),
                    "http_status": getattr(exc, "status", getattr(exc, "status_code", None)),
                    **({"analysis_status": "failed"} if analysis is not None else {}),
                })
                return
            if response is None:
                raise RuntimeError("模型未返回完整响应")
            self.resuming_request = False
            budget.output_recovery_pending = False
            blocks = response.tool_use_blocks if response.stop_reason == "tool_use" else []

            if analysis is not None:
                if response.stop_reason == "max_tokens":
                    # 截断的工具参数和草稿都不能入历史，升级预算后重新生成同一步。
                    if (iteration + 1 < self.max_iterations and self.recovery is not None
                            and self.recovery.handle_max_tokens(
                                self.recovery_state, messages, response, allow_continuation=False)):
                        budget.output_recovery_pending = True
                        continue
                    finish_reason = "max_tokens"
                    break
                if not blocks:
                    finish_reason = "analysis_not_finished"
                    break

            if response.stop_reason == "max_tokens" and self.recovery is not None:
                escalated = self.recovery_state.has_escalated
                continuing = self.recovery.handle_max_tokens(
                    self.recovery_state, messages, response,
                )
                if continuing:
                    budget.output_recovery_pending = True
                    if not escalated:
                        text = prefix
                        yield LoopEvent(type="text_reset", text=prefix)
                    continue
                # 恢复管理器已追加最后一次截断响应。
            else:
                messages.append({"role": "assistant", "content": blocks
                                 if analysis is not None else response.content})

            if not blocks:
                if not response.text.strip() or response.stop_reason in ("max_tokens", "tool_use"):
                    finish_reason = response.stop_reason if response.stop_reason != "end_turn" else "empty_response"
                    break
                await self.emit(EventType.STOP, stop_reason=response.stop_reason, response=response)
                yield LoopEvent(type="done", text=text, data={"stop_reason": response.stop_reason,
                                                               "delivery_status": "answered"})
                return

            execution_ids = [uuid.uuid4().hex for _ in blocks]
            analysis_batch = analysis.start_batch(blocks) if analysis is not None else None
            round_results: dict[str, tuple[LoopEvent, str | None]] = {}
            budget.tool_batches += 1
            budget.last_tool_batch = ToolCounts()
            async with aclosing(self._tool_events(
                messages, blocks, execution_ids, round_results,
                rejected=analysis_batch.rejected if analysis_batch is not None else {},
            )) as events:
                async for event in events:
                    if event.type == "tool_done":
                        execution = event.data.get("execution") or {}
                        if execution.get("termination_confirmed") is False and execution.get("failure_stage") in (
                            "cleanup", "supervision",
                        ):
                            progress.uncertain_tools = True
                            result_status = "termination_unconfirmed"
                        else:
                            result_status = "failed" if event.data.get("is_error") else "succeeded"
                        name = event.tool_name if event.tool_name in self.registry else "未注册工具"
                        budget.record_tool(name[:80], event.data["execution_id"], result_status)
                        arguments = event.data.get("input")
                        target = arguments.get("path", "") if isinstance(arguments, dict) else ""
                        target = target if isinstance(target, str) else ""
                        outcome = (event.tool_name, target, bool(event.data.get("is_error")))
                        tool_outcomes[outcome] = tool_outcomes.get(outcome, 0) + 1
                    yield event
            if analysis is not None and analysis_batch is not None:
                if analysis.record_batch_results(analysis_batch, blocks, messages[-1]["content"], execution_ids):
                    yield analysis.progress_event(progress.turn_id)
                reason = analysis.batch_stop_reason(analysis_batch)
                if reason:
                    finish_reason = reason
                    break
                # 静态分析按批次判断进展，同批多项失败不能抢先终止整轮。
                continue
            failure = self._record_tool_failures(progress, (
                round_results[execution_id] for execution_id in execution_ids
            ))
            if failure is not None:
                arguments = failure.data["input"]
                target = arguments.get("path") if isinstance(arguments, dict) else None
                failure_details = (failure.tool_name, target if isinstance(target, str) else "", failure.tool_output)
                finish_reason = "repeated_tool_failure"
                break
            if (round_results and all(result.tool_name == "read_file" and not result.data["is_error"]
                                      and result.data["metadata"].get("reused_from")
                                      for result, _ in round_results.values())):
                progress.no_progress_read_rounds += 1
            else:
                progress.no_progress_read_rounds = 0
            if progress.no_progress_read_rounds >= _MAX_NO_PROGRESS_READ_ROUNDS:
                finish_reason = "no_progress"
                break
        else:
            # 先尊重最后一轮已经得出的结束原因，只有自然耗尽才报告轮次上限。
            finish_reason = "max_iterations"

        async with aclosing(self._finish_without_answer(messages, text, finish_reason, failure=failure_details)) as events:
            async for event in events:
                yield event

    @staticmethod
    def _record_tool_failures(
        progress: TurnProgress, results: Iterable[tuple[LoopEvent, str | None]],
    ) -> LoopEvent | None:
        """按调用目标与错误类型累计；同批同目标成功优先，不依赖并发结束顺序。"""
        successes: set[_ToolCallKey] = set()
        failures: dict[_ToolCallKey, dict[_ToolErrorKey, tuple[int, LoopEvent]]] = {}
        for event, repeat_key in results:
            if repeat_key is None:
                # 没有专用规范化时按完整参数区分目标，不重写命令或保留大段写入内容。
                serialized = json.dumps(event.data["input"], sort_keys=True, separators=(",", ":"))
                repeat_key = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
            key = (event.tool_name, repeat_key)
            if not event.data["is_error"]:
                successes.add(key)
                continue
            execution = event.data["execution"]
            stage = execution.get("failure_stage")
            exit_code = execution.get("exit_code")
            error_key: _ToolErrorKey = event.tool_output
            if isinstance(stage, str) and stage and (exit_code is None or type(exit_code) is int):
                error_key = (stage, exit_code)
            errors = failures.setdefault(key, {})
            count = errors[error_key][0] if error_key in errors else 0
            errors[error_key] = (count + 1, event)

        streaks = progress.tool_failure_streaks
        for key in successes:
            streaks.pop(key, None)
        for key, errors in failures.items():
            if key in successes:
                continue
            previous = streaks.get(key, {})
            current = {error: previous.get(error, 0) + count for error, (count, _) in errors.items()}
            streaks[key] = current
            for error, count in current.items():
                if count >= _MAX_REPEATED_TOOL_FAILURES:
                    return errors[error][1]
        return None

    async def _prepare_analysis_source_check(
        self, path: str, expected_version: str, checks: asyncio.TaskGroup, ready: asyncio.Event,
    ) -> tuple[str | None, asyncio.Task[str | None] | None]:
        entry = self.registry.get("read_file")
        if entry is None or entry.freshness_token is None or self.permissions is None:
            return None, None
        fingerprint = entry.freshness_token

        async def read_version() -> str | None:
            try:
                return await asyncio.to_thread(fingerprint, {"path": path, "_evidence_path": path})
            except (OSError, ValueError, RuntimeError):
                # 文件可能被删除、无法访问，或解析到循环链接。
                return None

        async def check_after_hooks() -> str | None:
            await ready.wait()
            return await read_version()

        params = {"path": path}
        check_id = uuid.uuid4().hex
        blocked = await self.emit(EventType.PRE_TOOL_USE, tool_name="read_file", params=params,
                                  tool_id=check_id, execution_id=check_id, purpose="analysis_revalidation")
        version = None
        check = None
        if blocked is None:
            async with self.permissions.authorize("read_file", params) as (verdict, _):
                if verdict == Verdict.ALLOW:
                    version = await read_version()
                    if version == expected_version:
                        # 子任务只继承本次、该路径的授权，后续 Hook 和审批在父任务中执行。
                        check = checks.create_task(check_after_hooks())
        status = "已读取源码指纹。" if version else "无法校验源码版本。"
        await self.emit(EventType.POST_TOOL_USE, tool_name="read_file", tool_id=check_id,
                        execution_id=check_id, purpose="analysis_revalidation", output=status,
                        error=None if version else status)
        return version, check

    async def _finish_analysis(self, messages: list[dict[str, Any]], reason: str) -> AsyncIterator[LoopEvent]:
        analysis = self.progress.analysis
        async with aclosing(self.wait_events(
            analysis.revalidate(
                self._prepare_analysis_source_check,
                before_recheck=partial(self.emit, EventType.STOP, stop_reason=reason),
            ), "复核分析证据",
        )) as events:
            async for event in events:
                yield event
        text, complete = analysis.report(reason)
        messages.append({"role": "assistant", "content": [{"type": "text", "text": text}]})
        yield LoopEvent(type="text_delta", text=text)
        yield LoopEvent(type="done", text=text, data={"stop_reason": reason,
                                                        "delivery_status": "answered" if complete else "partial",
                                                        "analysis_status": "complete" if complete else "partial"})

    def _request_failure_delivery(self, exc: Exception, tool_outcomes: dict[tuple[str, str, bool], int],
                                  uncertain_tools: bool) -> str:
        if isinstance(exc, ModelRequestError):
            reason = str(exc)
        else:
            status = getattr(exc, "status_code", None)
            if isinstance(status, int):
                reason = f"模型服务返回 HTTP {status}"
            elif isinstance(exc, (ConnectionError, TimeoutError)):
                reason = "模型服务连接或请求超时"
            else:
                reason = "模型服务 API 请求失败"

        lines = [f"模型请求失败，本轮未完成。失败原因：{reason}",
                 f"失败阶段：模型请求，已发起 {self.request_details['attempt']} 次应用层尝试。"]
        if tool_outcomes:
            lines.append("本轮已记录的工具执行：")
            lines.extend(
                f"- {name}{f'（{target}）' if target else ''}："
                f"{'执行失败' if failed else '执行成功'}（{count} 次）"
                for (name, target, failed), count in list(tool_outcomes.items())[-8:]
            )
            if len(tool_outcomes) > 8:
                lines.append(f"另有 {len(tool_outcomes) - 8} 项工具统计未展示。")
        else:
            lines.append("本轮没有已完成的工具执行。")
        lines.append("未完成事项：模型没有确认任务结果，请核对上述执行记录后再判断是否完成。")
        if uncertain_tools:
            lines.append("部分工具的停止状态未确认；请先核对工作区或外部状态，不能直接续接。")
        return "\n".join(lines)

    async def _finish_without_answer(self, messages: list[dict[str, Any]], text: str,
                                     reason: str, *,
                                     failure: tuple[str, str, str] | None = None) -> AsyncIterator[LoopEvent]:
        """最多补充一次无工具总结；失败时明确告知缺少交付，不能静默结束。"""
        if self.progress.analysis is not None:
            async with aclosing(self._finish_analysis(messages, reason)) as events:
                async for event in events:
                    yield event
            return
        notices = {
            "max_iterations": "部分交付：已达到本轮执行轮次上限，已停止继续调用工具。整项任务的完成情况仍需核对。",
            "no_progress": "连续只读调用未产生新证据，已停止重复读取并根据已有结果整理结论。",
            "max_tokens": "模型输出达到长度上限，回答可能不完整。",
            "tool_use": "模型请求使用工具，但未提供有效工具调用。",
            "repeated_tool_failure": (
                f"工具 {failure[0]} 连续失败 {_MAX_REPEATED_TOOL_FAILURES} 次，已停止重复调用。"
                if failure else "工具连续失败，已停止重复调用。"
            ),
        }
        notice = notices.get(reason, "")
        if failure:
            tool_name, target, error = failure
            notice += (f"\n最后一次失败：{tool_name}{f'（{target}）' if target else ''}：{error}"
                       "\n请确认运行环境和目标路径后重试。")
        request_messages = list(messages)
        if request_messages and request_messages[-1].get("role") == "assistant":
            last_content = request_messages[-1].get("content")
            empty = (not last_content.strip() if isinstance(last_content, str) else not last_content or
                     all(isinstance(block, dict) and block.get("type") == "text" and
                         not block.get("text", "").strip() for block in last_content))
            if empty:
                request_messages.pop()
                messages.pop()
        request_messages.append({"role": "user", "content": (
            "请立即向用户交付本轮结果，不要调用任何工具或继续执行任务。"
            "根据本轮对话和已有工具结果，说明实际完成事项、相关文件、实际验证、失败或未完成事项。"
            "不要把计划、测试通过或工具调用结束当作任务已完成，不要编造结果。"
            "请使用用户的语言。" + notice
        )})
        answer = ""
        generated = False
        if reason == "repeated_tool_failure":
            answer = "本轮未能完成文件检查，已停止继续尝试。请确认当前运行环境与目标路径可访问后重试。"
        else:
            try:
                async with asyncio.timeout(self.final_answer_timeout), aclosing(
                    self._model_events(request_messages, False, final_only=True),
                ) as events:
                    async for event in events:
                        if event.type == "done":
                            response = event.response
                            if response.stop_reason == "end_turn" and not response.tool_use_blocks:
                                answer = response.text.strip()
                        elif event.type == "warning":
                            yield event
            except Exception as exc:
                if not is_model_request_failure(exc) and not isinstance(exc, PermissionError):
                    raise
                logger.warning("补充最终答复失败（%s）", type(exc).__name__)
            generated = bool(answer)
        if not answer:
            answer = "未能自动生成本轮结果说明，不能确认任务已完整交付。请核对本轮工具执行记录与工作区改动。"
            if reason == "max_iterations":
                budget = self.progress.budget
                labels = {"succeeded": "成功", "failed": "失败", "termination_unconfirmed": "终止未确认"}
                evidence = [f"- {ref['tool_name']}：{labels[ref['outcome']]}（{ref['execution_id']}）"
                            for ref in budget.evidence]
                answer = "\n".join([budget.tool_summary() + "。", *evidence, answer, "剩余事项未确认。"])
        delivery = "\n\n".join(part for part in (notice, answer) if part)
        messages.append({"role": "assistant", "content": [{"type": "text", "text": delivery}]})
        rendered = ("\n\n" if text else "") + delivery
        yield LoopEvent(type="text_delta", text=rendered)
        await self.emit(EventType.STOP, stop_reason=reason)
        yield LoopEvent(type="done", text=text + rendered,
                        data={"stop_reason": reason, "delivery_status": "partial",
                              "final_answer_generated": generated})

    async def emit(self, event_type: EventType, **data: Any) -> Any:
        """用同一会话上下文分发事件，使内置 Hook 和自定义 Hook 实际生效。"""
        return await self.event_bus.emit(Event(
            event_type, data={"agent": self.agent_name, **data}, context=self.event_context,
        ))

    async def wait_events(self, operation, phase: str, *, budget: TurnBudget | None = None) -> AsyncIterator[LoopEvent]:
        """等待异步阶段时定期报告状态，关闭生成器时回收操作。"""
        # 在创建子任务时传递计量上下文，生成器暂停时调用方不会继承它。
        token = maintenance_budget.set(budget)
        try:
            task = asyncio.create_task(operation)
        finally:
            maintenance_budget.reset(token)
        try:
            while not task.done():
                completed, _ = await asyncio.wait({task}, timeout=self.progress_interval)
                if not completed:
                    yield LoopEvent(type="warning", text=f"仍在{phase}，可取消当前请求。",
                                    data={"phase": phase, "agent": self.agent_name})
            await task
        finally:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def _tool_events(
        self, messages, blocks, execution_ids, round_results: dict[str, tuple[LoopEvent, str | None]],
        *, rejected: dict[int, str],
    ) -> AsyncIterator[LoopEvent]:
        cancelled_results: dict[str, ToolResult] = {}
        output_ready = asyncio.Event()
        output_chunks: dict[tuple[int, str], list[str]] = {}
        shells = {execution_id: _ShellExecution()
                  for index, (block, execution_id) in enumerate(zip(blocks, execution_ids))
                  if self.shell_executions is not None and index not in rejected and block["name"] == "bash"}

        async def execute(index: int, block: dict, execution_id: str):
            def publish_output(channel: str, text: str) -> None:
                output_chunks.setdefault((index, channel), []).append(text)
                output_ready.set()

            shell = shells.get(execution_id)
            if shell is not None:
                shell.task = asyncio.current_task()
            token = _current_shell_output.set(publish_output if self.shell_output and block["name"] == "bash" else None)
            try:
                return await self._execute_one(block, messages, execution_id=execution_id,
                                               rejection=rejected.get(index), cancelled_results=cancelled_results,
                                               shell=shell)
            finally:
                _current_shell_output.reset(token)

        tasks: list[asyncio.Task] = []
        output_wait = None
        if self.shell_executions is not None:
            self.shell_executions._active.update(shells)
        try:
            for block, execution_id in zip(blocks, execution_ids):
                yield LoopEvent(type="tool_start", tool_name=block["name"],
                                tool_id=block["id"], data={"input": block.get("input", {}),
                                "execution_id": execution_id, "agent": self.agent_name,
                                **({"stoppable": True} if execution_id in shells else {})})
            tasks = [asyncio.create_task(execute(index, block, execution_id))
                     for index, (block, execution_id) in enumerate(zip(blocks, execution_ids))]
            indexes = {task: index for index, task in enumerate(tasks)}
            pending = set(tasks)
            if self.shell_output and any(block["name"] == "bash" for block in blocks):
                output_wait = asyncio.create_task(output_ready.wait())
            while pending:
                completed, _ = await asyncio.wait(
                    pending | {output_wait} if output_wait else pending,
                    timeout=self.progress_interval, return_when=asyncio.FIRST_COMPLETED,
                )
                output_available = bool(output_chunks)
                if output_available:
                    # 先清空本批缓冲再 yield，避免消费者等待时阻塞子进程读管道。
                    chunks = output_chunks
                    output_chunks = {}
                    output_ready.clear()
                    for (index, channel), parts in chunks.items():
                        block = blocks[index]
                        yield LoopEvent(type="tool_output_delta", tool_name=block["name"], tool_id=block["id"],
                                        tool_output="".join(parts), data={
                                            "execution_id": execution_ids[index], "stream": channel,
                                            "agent": self.agent_name,
                                        })
                if output_wait in completed:
                    completed.remove(output_wait)
                    output_wait = asyncio.create_task(output_ready.wait())
                pending.difference_update(completed)
                waiting_tasks = [task for task in pending if not (
                    self.permissions and self.permissions.is_waiting_for_approval(task))]
                if not completed and not output_available and waiting_tasks:
                    waiting = [{"tool_name": blocks[indexes[task]]["name"],
                                "tool_id": blocks[indexes[task]]["id"]} for task in tasks
                               if task in waiting_tasks]
                    labels = ", ".join(f"{item['tool_name']} ({item['tool_id']})" for item in waiting[:5])
                    yield LoopEvent(type="warning", text=f"仍在等待 {len(waiting_tasks)} 个工具：{labels}；可取消当前请求。",
                                    data={"phase": "tools", "pending_tools": waiting, "agent": self.agent_name})
                for task in sorted(completed, key=indexes.__getitem__):
                    index = indexes[task]
                    block = blocks[index]
                    result, repeat_key = task.result()
                    event = LoopEvent(type="tool_done", tool_name=block["name"],
                                    tool_id=block["id"], tool_output=result.error or result.content,
                                    data={"input": block.get("input", {}), "is_error": bool(result.error),
                                          "execution": result.execution,
                                          "metadata": {key: result.metadata[key]
                                                       for key in ("reused_from", "repeat_count")
                                                       if key in result.metadata},
                                          "execution_id": execution_ids[index], "agent": self.agent_name})
                    round_results[execution_ids[index]] = (event, repeat_key)
                    yield event
        finally:
            if self.shell_executions is not None:
                for execution_id in shells:
                    self.shell_executions._active.pop(execution_id, None)
            if output_wait is not None:
                output_wait.cancel()
            for execution_id, task in zip(execution_ids, tasks):
                shell = shells.get(execution_id)
                # 单条停止已经触发清理时，整轮停止只等待其结果。
                if not task.done() and not (shell is not None and shell.stop_requested and task.cancelling()):
                    task.cancel()
            outcomes = await asyncio.gather(*tasks, return_exceptions=True)
            if output_wait is not None:
                await asyncio.gather(output_wait, return_exceptions=True)
            results = []
            for index, (block, execution_id) in enumerate(zip(blocks, execution_ids)):
                outcome = outcomes[index] if index < len(outcomes) else None
                result = outcome[0] if isinstance(outcome, tuple) else cancelled_results.get(execution_id)
                results.append(result.to_dict() if result is not None else
                               tool_result(block["id"], error="本轮请求已中断，工具结果不可用。"))
            messages.append({"role": "user", "content": results})

    async def _model_events(
        self, messages: list[dict[str, Any]], stream: bool, *, final_only: bool = False,
    ) -> AsyncIterator[LoopEvent | StreamEvent]:
        budget = self.progress.budget
        phase: RequestPhase = "final_answer" if final_only else (
            "output_recovery" if budget.output_recovery_pending else "main"
        )
        analysis = self.progress.analysis
        request = ModelRequest(
            messages, stream=stream, phase=phase, turn_id=self.progress.turn_id, turn_budget=budget,
            recovery=self.recovery, recovery_state=self.recovery_state,
            select_provider=self.provider_for_model or (lambda _: self.provider),
            list_tools=self.registry.list_tools, emit=self.emit,
            include_analysis_view=analysis.attach_view if analysis is not None else None,
            system_prompt=self.system_prompt, max_tokens=self.max_tokens,
            max_attempts=1 if final_only else self.model_max_attempts, resuming_request=self.resuming_request,
            model_timeout=self.model_timeout, model_connect_timeout=self.model_connect_timeout,
            model_idle_timeout=self.model_idle_timeout, progress_interval=self.progress_interval,
            agent_name=self.agent_name,
        )
        self.request_details = request.details
        async with aclosing(request.events()) as events:
            async for event in events:
                yield event

    # ── 内部辅助方法 ────────────────────────────────────

    async def _execute_one(self, block: dict[str, Any], messages: list[dict[str, Any]],
                           *, execution_id: str, rejection: str | None,
                           cancelled_results: dict[str, ToolResult],
                           shell: _ShellExecution | None) -> tuple[ToolResult, str | None]:
        """执行单个 tool_use 块，保留执行信息与原调用 ID。

        未注册的工具和执行异常均转换为错误结果，交由模型在后续轮次
        处理，避免单个工具失败直接中断同轮的其他工具调用。
        """
        tool_name = block["name"]
        tool_id = block["id"]
        tool_input = block.get("input", {})
        if rejection is not None:
            return ToolResult(tool_id, error=rejection), None

        error = None
        output = ""
        execution = {}
        metadata: dict[str, Any] = {}
        repeat_key = None
        cancellation = None
        dispatching = False
        try:
            if shell is not None and shell.stop_requested:
                raise asyncio.CancelledError
            blocked = await self.emit(EventType.PRE_TOOL_USE, tool_name=tool_name,
                                      params=tool_input, tool_id=tool_id, execution_id=execution_id)
            if blocked is not None:
                raise PermissionError(f"工具被 Hook 阻止：{blocked}")
            if self.permissions is None:
                dispatching = True
                result, repeat_key = await self._dispatch_authorized_tool(messages, block)
            else:
                async with self.permissions.authorize(tool_name, tool_input) as (verdict, reason):
                    if verdict != Verdict.ALLOW:
                        raise PermissionError(reason)
                    dispatching = True
                    result, repeat_key = await self._dispatch_authorized_tool(messages, block)
            output, error = result.content, result.error
            execution = result.execution
            metadata = result.metadata
        except asyncio.CancelledError as exc:
            stopped_this_command = shell is not None and shell.stop_requested
            if isinstance(exc, ToolCancelledError):
                output, error = exc.result.content, exc.result.error
                execution = exc.result.execution
                if stopped_this_command:
                    error = f"用户请求停止此命令。{error}"
                else:
                    cancellation = exc
            elif stopped_this_command:
                error = "用户请求停止此命令，进程树终止未确认。" if dispatching else "用户已取消命令，Shell 未启动。"
                execution = (dict(cancelled=False, termination_confirmed=False, failure_stage="cleanup") if dispatching
                             else dict(cancelled=True, termination_confirmed=None, failure_stage="cancelled_before_start"))
            else:
                raise
            # 整轮同时停止时，仍须保留清理结果以配对原调用。
            cancelled_results[execution_id] = ToolResult(tool_id, content=output, error=error, execution=execution)
        except Exception as exc:
            error = str(exc)
        finally:
            if shell is not None:
                shell.finished = True
        if (not error and tool_name in ANALYSIS_READ_TOOLS
                and self.progress.analysis is not None and len(output) > ANALYSIS_MAX_RESULT_CHARS):
            # 无磁盘回退时不把超大结果交给模型，也不将预览登记为完整证据。
            error = "静态分析单项输出超过 30,000 字符，请缩小读取或搜索范围后重试。"
        if error:
            await self.emit(EventType.ERROR, tool_name=tool_name, error=error)
        event = Event(EventType.POST_TOOL_USE, data={
            "agent": self.agent_name, "tool_name": tool_name, "tool_id": tool_id,
            "execution_id": execution_id,
            "output": error or output, "error": error,
            "execution": execution,
            "metadata": {key: metadata[key] for key in ("reused_from", "repeat_count")
                         if key in metadata},
            "reused_result": bool(metadata.get("reused_from")),
        }, context=self.event_context)
        await self.event_bus.emit(event)
        if cancellation is not None:
            raise cancellation
        return ToolResult(tool_id, content=str(event.data["output"]),
                          error=str(event.data["output"]) if error else None, execution=execution,
                          metadata=metadata), repeat_key

    async def _dispatch_authorized_tool(
        self, messages: list[dict[str, Any]], block: dict[str, Any],
    ) -> tuple[ToolResult, str | None]:
        cached, repeat_key = await self._reuse_read_result(messages, block, block["id"])
        if cached is not None:
            return cached, repeat_key
        result = await self.registry.dispatch(block["name"], block.get("input", {}), tool_use_id=block["id"])
        # 成功时以实际读取的范围为准。失败时使用授权范围内已解析的键，不写入会话历史。
        actual_key = result.metadata.get("repeat_key")
        return result, actual_key if isinstance(actual_key, str) else repeat_key

    async def _reuse_read_result(self, messages: list[dict[str, Any]], block: dict[str, Any],
                                 tool_id: str) -> tuple[ToolResult | None, str | None]:
        """复用仍有效的读取结果，并保留已有的规范化参数用于失败计数。"""
        entry = self.registry.get(block.get("name", ""))
        if (entry is None or entry.repeat_policy != "fresh_read"
                or entry.repeat_key is None or entry.freshness_token is None):
            return None, None
        arguments = block.get("input", {})
        if not isinstance(arguments, dict):
            return None, None
        repeat_key = None
        try:
            repeat_key = entry.repeat_key(arguments)
            if repeat_key is None:
                return None, None
            freshness = await asyncio.to_thread(entry.freshness_token, arguments)
        except (OSError, ValueError, KeyError, TypeError):
            return None, repeat_key

        results: dict[str, dict[str, Any]] = {}
        analysis = getattr(getattr(self, "progress", None), "analysis", None)
        analysis_calls = {item.call_id for item in analysis.evidence.values()} if analysis is not None else None
        for message in reversed(messages):
            content = message.get("content")
            if not isinstance(content, list):
                continue
            if message.get("role") == "user":
                for item in reversed(content):
                    if isinstance(item, dict) and item.get("type") == "tool_result":
                        results[item.get("tool_use_id", "")] = item
                continue
            if message.get("role") != "assistant":
                continue
            for item in reversed(content):
                if (not isinstance(item, dict) or item.get("type") != "tool_use"
                        or item.get("name") != block.get("name") or item.get("id") == tool_id):
                    continue
                source_id = item.get("id", "")
                if analysis_calls is not None and source_id not in analysis_calls:
                    continue
                prior_result = results.get(source_id)
                if prior_result is None or prior_result.get("is_error"):
                    continue
                metadata = prior_result.get("metadata", {})
                output = str(prior_result.get("content", ""))
                if (not isinstance(metadata, dict) or metadata.get("repeat_policy") != "fresh_read"
                        or metadata.get("repeat_key") != repeat_key
                        or metadata.get("freshness_token") != freshness
                        or hashlib.sha256(output.encode("utf-8")).hexdigest() != metadata.get("output_digest")
                        or metadata.get("reused_from")):
                    continue
                repeat_count = 1 + sum(
                    1 for prior_result in results.values()
                    if isinstance(prior_result.get("metadata"), dict)
                    and prior_result["metadata"].get("reused_from") == source_id
                )
                return ToolResult(
                    tool_use_id=tool_id,
                    content=(f"已复用同一会话中工具调用 {source_id} 的文件读取结果；"
                             "该结果与当前文件内容一致。若需要不同范围，请明确新的读取范围。"),
                    metadata={**metadata, "reused_from": source_id, "repeat_count": repeat_count},
                ), repeat_key
        return None, repeat_key
