"""一次 Web 应用生命周期内的会话、通知和运行资源。"""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from typing import Any

from fastapi import WebSocket, WebSocketDisconnect
from starlette.websockets import WebSocketState

from coding_agent.execution import AgentRuntime
from coding_agent.execution.loop import ShellExecutions


@dataclass
class PendingApproval:
    session_id: str
    future: asyncio.Future


@dataclass
class ActiveChat:
    session_id: str
    task: asyncio.Task
    stopping: bool = False
    pending_tools: dict[str, dict[str, Any] | None] = field(default_factory=dict)
    shell_executions: ShellExecutions = field(default_factory=ShellExecutions)


class WebState:
    def __init__(self) -> None:
        self.runtimes: dict[str, AgentRuntime] = {}
        self.session_locks: dict[str, asyncio.Lock] = {}
        self.workspace_locks: dict[str, asyncio.Lock] = {}
        self.pending_approvals: dict[str, PendingApproval] = {}
        self.active_chats: dict[str, ActiveChat] = {}
        # 所有 SSE 生产任务都要等待收尾，只有允许显式停止的任务才有 stop_id。
        self.producers: set[asyncio.Task] = set()
        self.subscribers: dict[str, set[asyncio.Queue]] = {}
        self.ws_connections: set[WebSocket] = set()
        self.closing = False

    async def broadcast(self, payload: dict[str, Any]) -> None:
        for ws in tuple(self.ws_connections):
            if ws.query_params.get("session_id", "default") != payload.get("session_id", "default"):
                continue
            try:
                await ws.send_json(payload)
            except (WebSocketDisconnect, OSError):
                self.ws_connections.discard(ws)

    async def publish(self, session_id: str, payload: dict[str, Any]) -> None:
        payload = {"session_id": session_id, **payload}
        for queue in tuple(self.subscribers.get(session_id, ())):
            queue.put_nowait(payload)
        await self.broadcast(payload)

    async def aclose(self) -> None:
        self.closing = True
        tasks = tuple(self.producers)
        for task in tasks:
            if not task.cancelling():
                task.cancel()
        for pending in tuple(self.pending_approvals.values()):
            pending.future.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        # 队友仍可能在退出时发布事件，先关闭 Runtime，再关闭通知连接。
        try:
            async with AsyncExitStack() as stack:
                for ws in tuple(self.ws_connections):
                    if ws.application_state == WebSocketState.CONNECTED:
                        stack.push_async_callback(ws.close, code=1001)
                for runtime in self.runtimes.values():
                    stack.push_async_callback(runtime.aclose)
        finally:
            self.runtimes.clear()
            self.session_locks.clear()
            self.workspace_locks.clear()
            self.pending_approvals.clear()
            self.active_chats.clear()
            self.producers.clear()
            self.subscribers.clear()
            self.ws_connections.clear()
