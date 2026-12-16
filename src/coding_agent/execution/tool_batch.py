"""同一轮工具请求的并发调度、输出通知与历史配对。"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import Any, Protocol

from coding_agent.tools.base import ToolResult
from coding_agent.tools.shell import _current_shell_output

from .events import LoopEvent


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


class _ExecuteOne(Protocol):
    async def __call__(
        self, block: dict[str, Any], messages: list[dict[str, Any]], *, execution_id: str,
        rejection: str | None, cancelled_results: dict[str, ToolResult], shell: _ShellExecution | None,
    ) -> tuple[ToolResult, str | None]: ...


class ToolBatch:
    """一个实例对应一批工具。完成事件可先发，批次退出时按请求顺序写入历史。"""

    def __init__(
        self, messages: list[dict[str, Any]], blocks: list[dict[str, Any]], *,
        execute_one: _ExecuteOne, rejected: dict[int, str], agent_name: str, progress_interval: float,
        shell_output: bool, shell_executions: ShellExecutions | None,
        waiting_for_approval: Callable[[asyncio.Task], bool] | None,
    ) -> None:
        self.execution_ids = [uuid.uuid4().hex for _ in blocks]
        self.results: dict[str, tuple[LoopEvent, str | None]] = {}
        self.interrupted_results: list[LoopEvent] = []
        self._messages = messages
        self._blocks = blocks
        self._execute_one = execute_one
        self._rejected = rejected
        self._agent_name = agent_name
        self._progress_interval = progress_interval
        self._shell_output = shell_output
        self._shell_executions = shell_executions
        self._waiting_for_approval = waiting_for_approval
        self._shells = {execution_id: _ShellExecution()
                        for index, (block, execution_id) in enumerate(zip(blocks, self.execution_ids))
                        if shell_executions is not None and index not in rejected and block["name"] == "bash"}
        self._cancelled_results: dict[str, ToolResult] = {}
        self._output_ready = asyncio.Event()
        self._output_chunks: dict[tuple[int, str], list[str]] = {}

    async def _execute(self, index: int) -> tuple[ToolResult, str | None]:
        block = self._blocks[index]
        execution_id = self.execution_ids[index]

        def publish_output(channel: str, text: str) -> None:
            self._output_chunks.setdefault((index, channel), []).append(text)
            self._output_ready.set()

        shell = self._shells.get(execution_id)
        if shell is not None:
            shell.task = asyncio.current_task()
        token = _current_shell_output.set(publish_output if self._shell_output and block["name"] == "bash" else None)
        try:
            return await self._execute_one(block, self._messages, execution_id=execution_id,
                                           rejection=self._rejected.get(index), cancelled_results=self._cancelled_results,
                                           shell=shell)
        finally:
            _current_shell_output.reset(token)

    def _drain_output(self) -> list[LoopEvent]:
        # 在向消费者交付前换掉缓冲区，子进程可以继续写下一批增量。
        chunks, self._output_chunks = self._output_chunks, {}
        self._output_ready.clear()
        return [LoopEvent(type="tool_output_delta", tool_name=self._blocks[index]["name"],
                          tool_id=self._blocks[index]["id"], tool_output="".join(parts),
                          data={"execution_id": self.execution_ids[index], "stream": channel, "agent": self._agent_name})
                for (index, channel), parts in chunks.items()]

    def _done_event(self, index: int, result: ToolResult, repeat_key: str | None) -> LoopEvent:
        block = self._blocks[index]
        execution_id = self.execution_ids[index]
        event = LoopEvent(type="tool_done", tool_name=block["name"], tool_id=block["id"],
                          tool_output=result.error or result.content,
                          data={"input": block.get("input", {}), "is_error": bool(result.error),
                                "execution": result.execution,
                                "metadata": {key: result.metadata[key] for key in ("reused_from", "repeat_count")
                                             if key in result.metadata},
                                "execution_id": execution_id, "agent": self._agent_name})
        self.results[execution_id] = (event, repeat_key)
        return event

    async def events(self) -> AsyncIterator[LoopEvent]:
        tasks: list[asyncio.Task] = []
        output_wait = None
        if self._shell_executions is not None:
            self._shell_executions._active.update(self._shells)
        try:
            for block, execution_id in zip(self._blocks, self.execution_ids):
                yield LoopEvent(type="tool_start", tool_name=block["name"], tool_id=block["id"],
                                data={"input": block.get("input", {}), "execution_id": execution_id,
                                      "agent": self._agent_name,
                                      **({"stoppable": True} if execution_id in self._shells else {})})
            tasks = [asyncio.create_task(self._execute(index)) for index in range(len(self._blocks))]
            indexes = {task: index for index, task in enumerate(tasks)}
            pending = set(tasks)
            if self._shell_output and any(block["name"] == "bash" for block in self._blocks):
                output_wait = asyncio.create_task(self._output_ready.wait())
            while pending:
                completed, _ = await asyncio.wait(
                    pending | {output_wait} if output_wait else pending,
                    timeout=self._progress_interval, return_when=asyncio.FIRST_COMPLETED,
                )
                output_available = bool(self._output_chunks)
                if output_available:
                    for event in self._drain_output():
                        yield event
                if output_wait in completed:
                    completed.remove(output_wait)
                    output_wait = asyncio.create_task(self._output_ready.wait())
                pending.difference_update(completed)
                if not completed and not output_available:
                    waiting = [self._blocks[indexes[task]] for task in tasks if task in pending
                               and not (self._waiting_for_approval and self._waiting_for_approval(task))]
                    if waiting:
                        labels = ", ".join(f"{block['name']} ({block['id']})" for block in waiting[:5])
                        yield LoopEvent(type="warning", text=f"仍在等待 {len(waiting)} 个工具：{labels}；可取消当前请求。",
                                        data={"phase": "tools", "agent": self._agent_name, "pending_tools": [
                                            {"tool_name": block["name"], "tool_id": block["id"]} for block in waiting]})
                for task in sorted(completed, key=indexes.__getitem__):
                    yield self._done_event(indexes[task], *task.result())
        finally:
            await self._finish(tasks, output_wait)

    async def _finish(self, tasks: list[asyncio.Task], output_wait: asyncio.Task | None) -> None:
        if self._shell_executions is not None:
            for execution_id in self._shells:
                self._shell_executions._active.pop(execution_id, None)
        if output_wait is not None:
            output_wait.cancel()
        # 仍在审批中的调用尚未分发，取消后可确认它没有启动。
        awaiting_approval = {task for task in tasks if not task.done() and self._waiting_for_approval
                             and self._waiting_for_approval(task)}
        for execution_id, task in zip(self.execution_ids, tasks):
            shell = self._shells.get(execution_id)
            # 单条停止已经触发清理时，整轮停止只等待其结果。
            if not task.done() and not (shell is not None and shell.stop_requested and task.cancelling()):
                task.cancel()
        outcomes = await asyncio.gather(*tasks, return_exceptions=True)
        if output_wait is not None:
            await asyncio.gather(output_wait, return_exceptions=True)
        results = []
        for index, (block, execution_id) in enumerate(zip(self._blocks, self.execution_ids)):
            outcome = outcomes[index] if index < len(outcomes) else None
            result = outcome[0] if isinstance(outcome, tuple) else self._cancelled_results.get(execution_id)
            if result is None:
                if index < len(tasks) and tasks[index] not in awaiting_approval:
                    result = ToolResult(block["id"], error="本轮请求已中断，工具结束状态未确认。",
                                        execution={"termination_confirmed": False, "failure_stage": "cleanup"})
                else:
                    result = ToolResult(block["id"], error="本轮请求已中断，工具未启动。",
                                        execution={"cancelled": True, "failure_stage": "cancelled_before_start"})
            results.append(result.to_dict())
            if execution_id not in self.results:
                self.interrupted_results.append(self._done_event(index, result, None))
        self._messages.append({"role": "user", "content": results})
