"""记录单轮执行预算和有界证据引用，不保存工具参数或模型输入输出。"""

import asyncio
from collections import deque
from collections.abc import AsyncIterator
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Literal

from coding_agent.providers.activity import RequestActivity

from .events import LoopEvent


RequestPhase = Literal["main", "output_recovery", "final_answer", "maintenance"]
ToolOutcome = Literal["succeeded", "failed", "termination_unconfirmed"]
_REFERENCE_LIMIT = 8
_REQUEST_LIMIT = 16


class TurnTimeExpired(Exception):
    """当前阶段已用完整次执行分配的时间。"""


class TurnDeadline:
    """同一次执行共享单调时钟截止点，收尾阶段可使用预留时间。"""

    def __init__(self, limit: float, final_answer_timeout: float) -> None:
        self.limit = limit
        self.deadline = asyncio.get_running_loop().time() + limit
        self.work_deadline = self.deadline - min(final_answer_timeout, limit / 5)
        self.finalizing = False
        self._active: asyncio.Timeout | None = None

    def remaining(self, *, for_work: bool = False) -> float:
        deadline = self.work_deadline if for_work else self.deadline
        return max(0.0, deadline - asyncio.get_running_loop().time())

    def begin_finalization(self) -> None:
        if self.finalizing:
            return
        self.finalizing = True
        if self._active is not None and not self._active.expired():
            self._active.reschedule(self.deadline)

    async def advance(self, events: AsyncIterator[LoopEvent]) -> LoopEvent | None:
        # 仅约束内部迭代。向 CLI / SSE 交还事件时没有计时器持有消费者任务。
        for_work = not self.finalizing
        if self.remaining(for_work=for_work) == 0:
            raise TurnTimeExpired
        timeout = asyncio.timeout_at(self.work_deadline if for_work else self.deadline)
        self._active = timeout
        try:
            async with timeout:
                return await anext(events, None)
        except TimeoutError as exc:
            if not timeout.expired():
                raise
            raise TurnTimeExpired from exc
        finally:
            self._active = None


@dataclass
class ToolCounts:
    succeeded: int = 0
    failed: int = 0
    termination_unconfirmed: int = 0

    def record(self, outcome: ToolOutcome) -> None:
        if outcome == "succeeded":
            self.succeeded += 1
        elif outcome == "failed":
            self.failed += 1
        else:
            self.termination_unconfirmed += 1

    def snapshot(self) -> dict[str, int]:
        return {"succeeded": self.succeeded, "failed": self.failed,
                "termination_unconfirmed": self.termination_unconfirmed}


@dataclass
class TurnBudget:
    deadline: TurnDeadline | None = None
    iterations_used: int = 0
    warning_sent: bool = False
    output_recovery_pending: bool = False
    tool_batches: int = 0
    tool_results: ToolCounts = field(default_factory=ToolCounts)
    last_tool_batch: ToolCounts = field(default_factory=ToolCounts)
    evidence: deque = field(default_factory=lambda: deque(maxlen=_REFERENCE_LIMIT))
    request_counts: dict[RequestPhase, int] = field(default_factory=lambda: {
        "main": 0, "output_recovery": 0, "final_answer": 0, "maintenance": 0,
    })
    recent_requests: deque = field(default_factory=lambda: deque(maxlen=_REQUEST_LIMIT))

    def record_tool(self, name: str, execution_id: str, outcome: ToolOutcome, target: str = "") -> None:
        self.tool_results.record(outcome)
        self.last_tool_batch.record(outcome)
        # 路径已出现在工具事件中。此处只保留有界路径显示，不保存命令、参数或文件正文。
        target = "".join(char if char.isprintable() else " " for char in target[:200]).strip()
        self.evidence.append({"tool_name": name, "execution_id": execution_id, "outcome": outcome,
                              **({"target": target} if target else {})})

    def record_request(self, request_id: str, phase: RequestPhase, attempts: int, activity: RequestActivity) -> None:
        self.request_counts[phase] += 1
        observed = activity.http_observation_supported
        self.recent_requests.append({
            "request_id": request_id, "phase": phase,
            "application_attempts": attempts, "application_retries": max(0, attempts - 1),
            "http_request_attempts": activity.http_request_attempts if observed else None,
            "http_retries": activity.http_retry_count if observed else None,
        })

    def snapshot(self, limit: int) -> dict:
        result = {
            "iterations_used": self.iterations_used, "iteration_limit": limit,
            "iterations_remaining": max(0, limit - self.iterations_used),
            "tool_batches": self.tool_batches, "tool_results": self.tool_results.snapshot(),
            "last_tool_batch": self.last_tool_batch.snapshot() if self.tool_batches else None,
            "evidence": list(self.evidence),
            "model_requests": {"counts": dict(self.request_counts), "recent": list(self.recent_requests)},
        }
        if self.deadline is not None:
            result.update(time_limit_seconds=self.deadline.limit, time_remaining_seconds=self.deadline.remaining())
        return result

    def tool_summary(self) -> str:
        counts = self.tool_results
        return (f"轮次内工具批次 {self.tool_batches}，成功 {counts.succeeded}，失败 {counts.failed}，"
                f"终止未确认 {counts.termination_unconfirmed}")


# 仅由当前执行段的维护任务继承，避免把并行队友或其他会话的请求归入主轮次。
maintenance_budget: ContextVar[TurnBudget | None] = ContextVar("coding_agent_maintenance_budget", default=None)
