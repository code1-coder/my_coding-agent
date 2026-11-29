"""一次模型请求的尝试、流式通知、恢复与清理。"""

from __future__ import annotations

import asyncio
import uuid
from contextlib import aclosing
from typing import Any, AsyncIterator, Awaitable, Callable

from coding_agent.context.compaction import INTERNAL_CONTEXT_KEY
from coding_agent.context.recovery import (
    RETRY_LABELS, RecoveryManager, RecoveryState, RetryBudget,
    is_model_request_failure, retry_after_deadline, retry_category,
)
from coding_agent.hooks.bus import EventType
from coding_agent.providers.activity import RequestActivity, _current_request_activity
from coding_agent.providers.base import (
    IncompleteStreamError, LLMProvider, ModelIdleTimeout, ModelRequestError,
    ProviderResponse, RecoverableModelRequestError, StreamEvent,
)

from ._stream_text import StreamText
from .events import LoopEvent
from .turn_budget import RequestPhase, TurnBudget, maintenance_budget


def _provider_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """清除运行时元数据，保留历史和工具结果的原始内容。"""
    provider_messages = [dict(message) for message in messages]
    for message in provider_messages:
        message.pop(INTERNAL_CONTEXT_KEY, None)
        content = message.get("content")
        if isinstance(content, list):
            message["content"] = [
                {key: value for key, value in block.items() if key != "metadata"}
                if isinstance(block, dict) and block.get("type") == "tool_result" else block
                for block in content
            ]
    return provider_messages


class ModelRequest:
    """单次逻辑请求持有队列与任务，关闭事件流时取消并等待任务收尾。"""

    def __init__(
        self, messages: list[dict[str, Any]], *,
        stream: bool, phase: RequestPhase, turn_id: str, turn_budget: TurnBudget,
        recovery: RecoveryManager | None, recovery_state: RecoveryState,
        select_provider: Callable[[str], LLMProvider],
        list_tools: Callable[[], list[dict[str, Any]]],
        emit: Callable[..., Awaitable[Any]],
        include_analysis_view: Callable[[list[dict[str, Any]]], None] | None,
        system_prompt: str, max_tokens: int, max_attempts: int, resuming_request: bool,
        model_timeout: float, model_connect_timeout: float, model_idle_timeout: float,
        progress_interval: float, agent_name: str,
    ) -> None:
        self.messages = messages
        self.stream = stream
        self.phase = phase
        self.final_only = phase == "final_answer"
        self.turn_budget = turn_budget
        self.recovery = recovery
        self.recovery_state = recovery_state
        self.select_provider = select_provider
        self.list_tools = list_tools
        self.emit = emit
        self.include_analysis_view = include_analysis_view
        self.system_prompt = system_prompt
        self.max_tokens = max_tokens
        self.resuming_request = resuming_request
        self.model_timeout = model_timeout
        self.model_connect_timeout = model_connect_timeout
        self.model_idle_timeout = model_idle_timeout
        self.progress_interval = progress_interval
        self.agent_name = agent_name

        self._queue: asyncio.Queue[LoopEvent | StreamEvent | None] = asyncio.Queue()
        self._loop = asyncio.get_running_loop()
        self._started_at = self._loop.time()
        self._deadline = self._started_at + model_timeout
        self._attempts = 0
        self._activity = RequestActivity()
        self._retry_until: float | None = None
        self._response_submitted = False
        request_id = uuid.uuid4().hex
        self.details = {"attempt": 0, "max_attempts": max_attempts,
                        "turn_id": turn_id, "logical_request_id": request_id}
        self._budget = RetryBudget(max_attempts, self._deadline, on_wait=self._retry_wait)

    async def events(self) -> AsyncIterator[LoopEvent | StreamEvent]:
        task = asyncio.create_task(self._run())
        try:
            while True:
                try:
                    event = await asyncio.wait_for(self._queue.get(), timeout=self.progress_interval)
                except TimeoutError:
                    warning = self._wait_warning()
                    if warning is not None:
                        yield warning
                    continue
                if event is None:
                    break
                if event.type in ("text_delta", "text_reset", "done", "warning"):
                    yield event
            await task
        finally:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            self.turn_budget.record_request(
                self.details["logical_request_id"], self.phase, self._attempts, self._activity,
            )

    async def _run(self) -> None:
        overall = asyncio.timeout_at(self._deadline)
        # 恢复管理器可能在同一模型请求内触发独立的上下文摘要。
        token = maintenance_budget.set(self.turn_budget)
        try:
            try:
                async with overall:
                    if self.recovery is not None and not self.final_only:
                        response = await self.recovery.call(
                            self._attempt, self.recovery_state, self.messages, max_tokens=self.max_tokens,
                            budget=self._budget,
                        )
                    else:
                        response = await self._attempt()
            except TimeoutError as exc:
                if not overall.expired():
                    raise
                raise RecoverableModelRequestError(
                    f"模型请求超过总时限 {self.model_timeout:g} 秒（含重试与恢复），已停止等待。"
                    + ("部分正文已显示，未自动重放。" if self._response_submitted else ""),
                    category="total_timeout",
                ) from exc
            if response is None:
                raise ModelRequestError("模型上下文超出限制，无法在剩余尝试内恢复。")
            self._queue.put_nowait(StreamEvent(type="done", response=response))
        finally:
            maintenance_budget.reset(token)
            self._queue.put_nowait(None)

    async def _attempt(self) -> ProviderResponse:
        stream_text = StreamText()
        nonstream_submitted = False
        self._retry_until = None
        provider = self.select_provider(self.recovery_state.current_model)
        show_text = self.include_analysis_view is None
        self._activity.begin_provider_attempt(
            http_observed=bool(getattr(provider, "http_activity_supported", False)),
        )
        activity_token = _current_request_activity.set(self._activity)
        idle_timeout = asyncio.timeout(None)
        try:
            blocked = await self.emit(EventType.PRE_LLM_CALL, messages=self.messages,
                                      purpose="agent", model=provider.model_id,
                                      analysis=self.include_analysis_view is not None)
            if blocked is not None:
                raise PermissionError(f"模型调用被 Hook 阻止：{blocked}")
            provider_messages = _provider_messages(self.messages)
            if self.include_analysis_view is not None:
                self.include_analysis_view(provider_messages)
            kwargs = dict(
                messages=provider_messages, tools=[] if self.final_only else self.list_tools(),
                system=self.system_prompt, max_tokens=(
                    self.recovery.current_max_tokens(self.recovery_state) if self.recovery else self.max_tokens
                ),
            )
            async with idle_timeout:
                self._activity.monitor_idle_timeout(
                    idle_timeout, self.model_idle_timeout,
                    wait_for_http_request=bool(getattr(provider, "http_activity_supported", False)),
                )
                self._activity.mark_request_started()
                self._attempts += 1
                self.details.update(attempt=self._attempts, request_id=uuid.uuid4().hex)
                if self._attempts > 1 or self.resuming_request:
                    self._queue.put_nowait(LoopEvent(type="warning", text=(
                        f"已开始第 {self._attempts}/{self._budget.maximum} 次模型调用，尚未确认响应。"
                    ), data={**self.details, "phase": "requesting"}))
                if self.stream:
                    response = await self._read_stream(provider, kwargs, stream_text, show_text)
                else:
                    response = await provider.create_message(**kwargs)
                    if response.text and show_text:
                        nonstream_submitted = self._response_submitted = True
                        self._queue.put_nowait(StreamEvent(type="text_delta", text=response.text))
            if response is None:
                raise IncompleteStreamError("模型响应流未正常结束")
            if self.stream and show_text:
                update = stream_text.reconcile(response.text or "")
                if update is not None:
                    action, output = update
                    if action == "append":
                        self._response_submitted = True
                        self._queue.put_nowait(StreamEvent(type="text_delta", text=output))
                    else:
                        self._queue.put_nowait(LoopEvent(type="text_reset", text=output,
                                                        data={"reason": "response_reconciliation"}))
            await self.emit(EventType.POST_LLM_CALL, response=response,
                            usage=response.usage, purpose="agent")
            return response
        except Exception as exc:
            error = ModelIdleTimeout(
                f"模型请求空闲超时：连续 {self.model_idle_timeout:g} 秒没有可观测活动，"
                "单次尝试已停止。"
            ) if idle_timeout.expired() and isinstance(exc, TimeoutError) else exc
            category, status = retry_category(error)
            await self.emit(EventType.ERROR, error=type(error).__name__, purpose="agent")
            sent_text = stream_text.has_submitted_text or nonstream_submitted
            if sent_text and category is not None:
                raise RecoverableModelRequestError(
                    f"{RETRY_LABELS[category]}，已显示部分内容，未自动重放。",
                    category=category, status=status, retry_at=retry_after_deadline(error, self._loop.time()),
                ) from error
            if sent_text and is_model_request_failure(error):
                status = getattr(error, "status_code", None)
                reason = f"模型服务返回 HTTP {status}" if isinstance(status, int) else "模型请求失败"
                raise ModelRequestError(f"{reason}，已显示部分内容，未自动重放。") from error
            if error is not exc:
                raise error from exc
            raise
        finally:
            self._activity.stop_idle_timeout_monitoring()
            _current_request_activity.reset(activity_token)

    async def _read_stream(
        self, provider: LLMProvider, kwargs: dict[str, Any], stream_text: StreamText, show_text: bool,
    ) -> ProviderResponse | None:
        response = None
        async with aclosing(provider.stream_message(**kwargs)) as events:
            async for event in events:
                if event.type == "done":
                    response = event.response
                    continue
                self._activity.mark_model_event(event.type)
                if event.type != "text_delta":
                    self._queue.put_nowait(event)
                    continue
                if not show_text:
                    continue  # 未经过检查点校验的草稿不算已向用户提交。
                output = stream_text.push(event.text or "")
                if output is not None:
                    self._response_submitted = True
                    self._queue.put_nowait(StreamEvent(type="text_delta", text=output))
        return response

    def _retry_wait(self, category: str, status: int | None, delay: float) -> None:
        now = self._loop.time()
        self._retry_until = now + delay
        label = f"HTTP {status}" if status else RETRY_LABELS[category]
        self._queue.put_nowait(LoopEvent(type="warning", text=(
            f"{label}；将在 {delay:.1f} 秒后尝试第 {self._attempts + 1}/{self._budget.maximum} 次，"
            f"总预算剩余 {max(0., self._deadline - now):.1f} 秒，可取消。"
        ), data={**self.details, "phase": "retry_wait", "next_attempt": self._attempts + 1,
                 "delay_seconds": delay, "remaining_total_seconds": max(0., self._deadline - now),
                 "error_category": category, "http_status": status, "retryable": True}))

    def _wait_warning(self) -> LoopEvent | None:
        now = self._loop.time()
        if self._retry_until is not None:
            return LoopEvent(type="warning", text=(
                f"正在等待重试，预计还需 {max(0., self._retry_until - now):.1f} 秒，可取消。"
            ), data={**self.details, "phase": "retry_wait",
                     "remaining_total_seconds": max(0., self._deadline - now),
                     "retry_wait_remaining_seconds": max(0., self._retry_until - now)})
        if (self._activity.last_activity_type in {
                "text_delta", "tool_use_start", "tool_input",
        } and self._activity.last_activity_at is not None
                and now - self._activity.last_activity_at < self.progress_interval):
            return None
        elapsed = now - self._started_at
        if self._activity.last_activity_type is None:
            activity_text = (
                "尚未收到可观测的模型流或 HTTP 活动，服务端状态未知"
                if self.stream else "当前为非流式请求，调用完成前没有可观测的中间事件"
            )
            idle_seconds = None
            activity_type = None
        else:
            activity_type = self._activity.last_activity_type
            idle_seconds = now - self._activity.last_activity_at
            activity_label = {
                "text_delta": "文本增量",
                "tool_use_start": "工具调用声明",
                "tool_input": "工具参数增量",
                "http_request_started": f"HTTP 请求已发出，尚未收到响应（距发送 {idle_seconds:.1f} 秒）",
                "http_response": (
                    f"已收到 HTTP {self._activity.last_http_status} 响应，"
                    f"尚未收到响应数据（距响应 {idle_seconds:.1f} 秒）"
                ),
                "http_response_data": "HTTP 响应数据",
                "http_error": f"HTTP 请求发生连接错误（距错误 {idle_seconds:.1f} 秒）",
                "request_started": "模型请求处理中，尚无可观测的模型响应",
            }.get(activity_type, "模型流事件")
            if activity_type in {
                    "http_request_started", "http_response", "http_error", "request_started",
            }:
                activity_text = activity_label
            else:
                activity_text = f"最近收到{activity_label}，{idle_seconds:.1f}秒前"
        retry_count = max(0, self._attempts - 1)
        http_retry_count = self._activity.http_retry_count
        remaining_total = max(0.0, self.model_timeout - elapsed)
        retry_summary = (
            f"HTTP 请求{self._activity.http_request_attempts}次（SDK HTTP 重试"
            f"{http_retry_count}次）"
            if self._activity.http_observation_supported
            else "HTTP 网络计数不可用（当前 Provider 未接入 HTTP 观测）"
        )
        return LoopEvent(
            type="warning",
            text=(f"模型请求已等待{elapsed:.1f}秒；{activity_text}；应用层共调用"
                  f"{self._attempts}次（额外恢复尝试{retry_count}次），{retry_summary}；"
                  f"连接上限 {self.model_connect_timeout:.1f} 秒、空闲上限 "
                  f"{self.model_idle_timeout:.1f} 秒；总预算 {self.model_timeout:.1f} 秒，"
                  f"剩余 {remaining_total:.1f} 秒，可取消当前请求。"),
            data={
                "phase": "model",
                **self.details,
                "agent": self.agent_name,
                "request_elapsed_seconds": elapsed,
                "connect_timeout_seconds": self.model_connect_timeout,
                "idle_timeout_seconds": self.model_idle_timeout,
                "total_timeout_seconds": self.model_timeout,
                "remaining_total_seconds": remaining_total,
                "last_protocol_event": (
                    activity_type if self._activity.last_activity_source == "model" else None
                ),
                "last_activity_type": activity_type,
                "last_activity_source": self._activity.last_activity_source,
                "seconds_since_protocol_event": (
                    idle_seconds if self._activity.last_activity_source == "model" else None
                ),
                "request_attempts": self._attempts,
                "application_retry_count": retry_count,
                "http_request_attempts": self._activity.http_request_attempts,
                "http_retry_count": http_retry_count,
                "http_observation_supported": self._activity.http_observation_supported,
                "last_http_status": self._activity.last_http_status,
            },
        )
