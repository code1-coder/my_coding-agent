"""记录单轮执行预算和有界证据引用，不保存工具参数或模型输入输出。"""

from collections import deque
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Literal

from coding_agent.providers.activity import RequestActivity


RequestPhase = Literal["main", "output_recovery", "final_answer", "maintenance"]
ToolOutcome = Literal["succeeded", "failed", "termination_unconfirmed"]
_REFERENCE_LIMIT = 8
_REQUEST_LIMIT = 16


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

    def record_tool(self, name: str, execution_id: str, outcome: ToolOutcome) -> None:
        self.tool_results.record(outcome)
        self.last_tool_batch.record(outcome)
        self.evidence.append({"tool_name": name, "execution_id": execution_id, "outcome": outcome})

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
        return {
            "iterations_used": self.iterations_used, "iteration_limit": limit,
            "iterations_remaining": max(0, limit - self.iterations_used),
            "tool_batches": self.tool_batches, "tool_results": self.tool_results.snapshot(),
            "last_tool_batch": self.last_tool_batch.snapshot() if self.tool_batches else None,
            "evidence": list(self.evidence),
            "model_requests": {"counts": dict(self.request_counts), "recent": list(self.recent_requests)},
        }

    def tool_summary(self) -> str:
        counts = self.tool_results
        return (f"轮次内工具批次 {self.tool_batches}，成功 {counts.succeeded}，失败 {counts.failed}，"
                f"终止未确认 {counts.termination_unconfirmed}")


# 仅由当前执行段的维护任务继承，避免把并行队友或其他会话的请求归入主轮次。
maintenance_budget: ContextVar[TurnBudget | None] = ContextVar("coding_agent_maintenance_budget", default=None)
