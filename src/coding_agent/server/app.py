"""网页控制台：HTTP、SSE 和 WebSocket 适配器，执行逻辑统一交给 AgentRuntime。"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from contextlib import aclosing, asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Literal

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, StrictStr

from coding_agent.agents.tasks import TaskBoard
from coding_agent.config import load_config
from coding_agent.hooks.bus import EventType
from coding_agent.execution import AgentRuntime
from coding_agent.execution.loop import ShellExecutions, resolve_analysis_dimensions
from coding_agent.memory import MemoryStore
from coding_agent.execution.runtime import RetryUnavailable, build_provider

logger = logging.getLogger(__name__)

sessions: dict[str, list[dict[str, Any]]] = {}
runtimes: dict[str, AgentRuntime] = {}
ws_connections: set[WebSocket] = set()
_session_locks: dict[str, asyncio.Lock] = {}
_workspace_locks: dict[str, asyncio.Lock] = {}
_subscribers: dict[str, set[asyncio.Queue]] = {}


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


pending_approvals: dict[str, PendingApproval] = {}
_active_chats: dict[str, ActiveChat] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """服务关闭时停止队友、取消审批等待并关闭所有会话客户端。"""
    try:
        yield
    finally:
        for pending in list(pending_approvals.values()):
            pending.future.cancel()
        await asyncio.gather(*(runtime.aclose() for runtime in runtimes.values()),
                             return_exceptions=True)
        runtimes.clear()
        sessions.clear()
        pending_approvals.clear()
        _active_chats.clear()
        _subscribers.clear()
        _session_locks.clear()
        _workspace_locks.clear()
        ws_connections.clear()


app = FastAPI(title="coding-agent", version="0.1.0", lifespan=lifespan)
_WEB_DIR = Path(__file__).resolve().parent.parent.parent.parent / "web"
if _WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(_WEB_DIR)), name="static")


def _get_provider(cfg):
    """保留可替换的入口，实际模型选择使用公共工厂。"""
    return build_provider(cfg)


async def _broadcast_ws(payload: dict[str, Any]) -> None:
    """仅向同一会话广播，避免不同页面收到其他会话的工具或审批信息。"""
    dead = set()
    for ws in list(ws_connections):
        if ws.query_params.get("session_id", "default") != payload.get("session_id", "default"):
            continue
        try:
            await ws.send_json(payload)
        except Exception:
            dead.add(ws)
    ws_connections.difference_update(dead)


async def _publish(session_id: str, payload: dict[str, Any]) -> None:
    payload = {"session_id": session_id, **payload}
    for queue in tuple(_subscribers.get(session_id, ())):
        queue.put_nowait(payload)
    await _broadcast_ws(payload)


async def _get_runtime(session_id: str) -> AgentRuntime:
    """按会话复用运行层，使背景任务、Hook 状态和历史在请求间保持连续。"""
    lock = _session_locks.setdefault(session_id, asyncio.Lock())
    async with lock:
        cfg = load_config()
        current = runtimes.get(session_id)
        if current is not None:
            return current
        workspace = str(Path(cfg.workdir).resolve())
        workspace_lock = _workspace_locks.setdefault(workspace, asyncio.Lock())

        async def approve(tool_name, params, reason):
            approval_id = uuid.uuid4().hex
            future = asyncio.get_running_loop().create_future()
            pending_approvals[approval_id] = PendingApproval(session_id, future)
            try:
                await _publish(session_id, {
                    "type": "approval_required", "approval_id": approval_id,
                    "tool_name": tool_name, "input": params, "reason": reason,
                })
                return await asyncio.wait_for(future, timeout=120)
            except asyncio.TimeoutError:
                return False
            finally:
                pending_approvals.pop(approval_id, None)
                await _publish(session_id, {"type": "approval_finished", "approval_id": approval_id})

        runtime = AgentRuntime(cfg, provider_factory=_get_provider, session_id=session_id,
                               approval_handler=approve, workspace_lock=workspace_lock)

        async def notify_tool(event):
            await _broadcast_ws({
                "session_id": session_id, "type": "tool_use",
                "tool_id": event.data.get("tool_id", ""),
                "execution_id": event.data.get("execution_id", ""),
                "agent": event.data.get("agent", "lead"),
                "tool_name": event.data["tool_name"], "input": event.data.get("params", {}),
            })

        runtime.bus.subscribe(EventType.PRE_TOOL_USE, notify_tool, priority=90)

        async def notify_tool_done(event):
            payload = {
                "session_id": session_id, "type": "tool_done",
                "tool_id": event.data.get("tool_id", ""),
                "execution_id": event.data.get("execution_id", ""),
                "agent": event.data.get("agent", "lead"),
                "tool_name": event.data["tool_name"],
                "output": str(event.data.get("output", ""))[:4000],
                "is_error": bool(event.data.get("error")),
                "execution": event.data.get("execution", {}),
            }
            # 取消时 AgentLoop 会发布结果，但不会继续产出本轮的迭代事件。
            # 只为认领了该 execution_id 的对话保留结果，避免混入后台队友的事件。
            for active in _active_chats.values():
                if active.session_id == session_id and payload["execution_id"] in active.pending_tools:
                    active.pending_tools[payload["execution_id"]] = payload
            await _broadcast_ws(payload)

        runtime.bus.subscribe(EventType.POST_TOOL_USE, notify_tool_done, priority=90)
        try:
            await runtime.start()
        except BaseException:
            await runtime.aclose()
            raise
        runtimes[session_id] = runtime
        sessions[session_id] = runtime.messages
        return runtime


@app.get("/health")
async def health():
    """检查服务是否存活，不调用模型。"""
    return {"status": "ok"}


@app.get("/tasks")
async def list_tasks():
    """复用 TaskBoard，并与工具执行使用相同的配置工作目录。"""
    cfg = load_config()
    return {"tasks": [task.to_dict() for task in TaskBoard(workdir=cfg.workdir).list_all()]}


class CreateTaskRequest(BaseModel):
    """网页手动创建任务的输入，限制长度并拒绝未知字段。"""

    model_config = ConfigDict(extra="forbid")
    subject: StrictStr = Field(min_length=1, max_length=200)
    description: StrictStr = Field(default="", max_length=10000)
    blockedBy: list[StrictStr] = Field(default_factory=list, max_length=100)


class TaskActionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["claim", "complete"]


def _task_board_and_lock() -> tuple[TaskBoard, asyncio.Lock]:
    """手动任务操作与智能体复用任务模块及工作区锁。"""
    workspace = str(Path(load_config().workdir).resolve())
    return TaskBoard(workdir=workspace), _workspace_locks.setdefault(workspace, asyncio.Lock())


@app.post("/tasks", status_code=201)
async def create_task(body: CreateTaskRequest):
    board, lock = _task_board_and_lock()
    subject = body.subject.strip()
    if not subject:
        raise HTTPException(422, "任务名称不能为空")
    async with lock:
        for dependency in body.blockedBy:
            try:
                task = board.get(dependency)
                if task.status == "deleted":
                    raise ValueError("依赖任务已删除")
            except (ValueError, FileNotFoundError):
                raise HTTPException(422, "依赖任务不存在或无效")
        task = board.create(subject, body.description.strip(), list(dict.fromkeys(body.blockedBy)))
    return {"task": task.to_dict()}


@app.patch("/tasks/{task_id}")
async def transition_task(task_id: str, body: TaskActionRequest):
    """通过 TaskBoard 的状态转换保留依赖检查，避免前端任意改写状态。"""
    board, lock = _task_board_and_lock()
    async with lock:
        try:
            task = board.get(task_id)
        except (ValueError, FileNotFoundError):
            raise HTTPException(404, "任务不存在")
        if body.action == "claim":
            result = board.try_claim(task_id, owner="manual")
            if result.status != "claimed":
                raise HTTPException(409, "任务已被认领、状态已变化或仍有未完成的依赖")
            return {"task": result.task.to_dict()}
        else:
            if task.status != "in_progress":
                raise HTTPException(409, "只能完成正在处理的任务")
            board.complete(task_id)
        return {"task": board.get(task_id).to_dict()}


@app.get("/workspace")
async def workspace_snapshot(session_id: str = "default"):
    """读取看板需要的安全配置和模块快照；不创建模型客户端、不消费邮箱。"""
    cfg = load_config()
    workspace = Path(cfg.workdir).resolve()
    runtime = runtimes.get(session_id)
    running = bool(runtime and runtime.turn_lock.locked())
    team = [{"name": "lead", "role": "主智能体", "state": "working" if running else "idle"}]
    if runtime:
        team.extend({"name": name, "role": "后台队友", "state": "active"}
                    for name in runtime.team.active_names)
    # 仅显式列出界面字段，不能将含有 API 密钥的 Config 整体序列化。
    return {
        "project": workspace.name, "workdir": str(workspace), "model": cfg.model_id,
        "memories": MemoryStore(workdir=workspace).list_files(), "team": team,
        "running": running,
        "usage": {"input_tokens": runtime.usage.input_tokens if runtime else 0,
                  "output_tokens": runtime.usage.output_tokens if runtime else 0},
    }


@app.get("/")
async def index():
    index_path = _WEB_DIR / "index.html"
    if index_path.exists():
        return HTMLResponse(index_path.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>coding-agent</h1><p>找不到 web/index.html</p>")


@app.post("/approvals/{approval_id}")
async def resolve_approval(approval_id: str, request: Request):
    """只接受对应会话提交的布尔审批结果；过期或重复审批不会重新执行工具。"""
    body = await request.json()
    if not isinstance(body, dict):
        raise HTTPException(422, "请求体必须是 JSON 对象")
    pending = pending_approvals.get(approval_id)
    if pending is None or pending.future.done():
        raise HTTPException(404, "审批已结束或不存在")
    if body.get("session_id") != pending.session_id:
        raise HTTPException(403, "审批不属于当前会话")
    if type(body.get("approved")) is not bool:
        raise HTTPException(422, "approved 必须是布尔值")
    pending.future.set_result(body["approved"])
    return {"status": "ok"}


@app.post("/chat")
async def chat(request: Request):
    """将公共运行事件实时编码为 SSE，连接中断时取消该轮请求及相关等待。"""
    body = await request.json()
    if not isinstance(body, dict):
        raise HTTPException(422, "请求体必须是 JSON 对象")
    prompt = body.get("prompt", "")
    session_id = body.get("session_id", "default")
    if not isinstance(prompt, str) or not prompt.strip():
        return StreamingResponse(_single_event({"type": "error", "message": "Empty prompt"}),
                                 media_type="text/event-stream")
    if not isinstance(session_id, str) or not session_id or len(session_id) > 200:
        raise HTTPException(422, "session_id 必须是长度不超过 200 的非空字符串")

    mode = body.get("mode", "default")
    if mode not in ("default", "analysis"):
        raise HTTPException(422, "mode 必须是 default 或 analysis")
    analysis = mode == "analysis"
    dimensions = body.get("analysis_dimensions")
    if "analysis_dimensions" in body and not isinstance(dimensions, list):
        raise HTTPException(422, "analysis_dimensions 必须是数组")
    try:
        scope = resolve_analysis_dimensions(analysis, dimensions)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return _chat_response(session_id, prompt=prompt, analysis=analysis, analysis_dimensions=scope,
                          stop_confirmation=body.get("stop_confirmation") is True,
                          shell_output=body.get("shell_output") is True)


@app.post("/chat/retry")
async def retry_chat(request: Request):
    body = await request.json()
    if not isinstance(body, dict):
        raise HTTPException(422, "请求体必须是 JSON 对象")
    session_id = body.get("session_id")
    recovery_id = body.get("recovery_id")
    if not isinstance(session_id, str) or not 1 <= len(session_id) <= 200:
        raise HTTPException(422, "session_id 必须是长度不超过 200 的非空字符串")
    if not isinstance(recovery_id, str) or not 1 <= len(recovery_id) <= 64:
        raise HTTPException(422, "缺少有效的 recovery_id")
    runtime = runtimes.get(session_id)
    if runtime is None:
        raise HTTPException(404, "当前会话没有可续接请求")
    try:
        runtime.check_retry(recovery_id)
    except RetryUnavailable as exc:
        raise HTTPException(409, str(exc)) from exc
    return _chat_response(session_id, retry=(runtime, recovery_id),
                          stop_confirmation=body.get("stop_confirmation") is True,
                          shell_output=body.get("shell_output") is True)


class StopChatRequest(BaseModel):
    session_id: StrictStr = Field(min_length=1, max_length=200)


def _get_active_chat(stop_id: str, session_id: str) -> ActiveChat:
    active = _active_chats.get(stop_id)
    if active is None or active.task.done():
        raise HTTPException(404, "对话已结束或不存在")
    if active.session_id != session_id:
        raise HTTPException(403, "对话不属于当前会话")
    return active


@app.post("/chat/{stop_id}/stop", status_code=202)
async def stop_chat(stop_id: str, body: StopChatRequest):
    active = _get_active_chat(stop_id, body.session_id)
    if not active.stopping:
        active.stopping = True
        active.task.cancel()
    return {"status": "stopping"}


@app.post("/chat/{stop_id}/tools/{execution_id}/stop", status_code=202)
async def stop_shell(stop_id: str, execution_id: str, body: StopChatRequest):
    active = _get_active_chat(stop_id, body.session_id)
    if active.stopping:
        raise HTTPException(409, "本轮对话正在停止")
    if execution_id not in active.pending_tools or not active.shell_executions.request_stop(execution_id):
        raise HTTPException(404, "可停止的 Shell 命令已结束或不存在")
    return {"status": "stopping", "execution_id": execution_id}


def _chat_response(session_id: str, *, prompt: str = "", analysis: bool = False,
                   analysis_dimensions: tuple[str, ...] | None = None, shell_output: bool = False,
                   retry: tuple[AgentRuntime, str] | None = None, stop_confirmation: bool = False):
    async def event_stream() -> AsyncIterator[str]:
        queue: asyncio.Queue = asyncio.Queue()
        sentinel = object()
        subscribers = _subscribers.setdefault(session_id, set())
        subscribers.add(queue)
        stop_id = uuid.uuid4().hex if stop_confirmation else None
        active = None

        async def produce():
            try:
                if stop_id is not None:
                    queue.put_nowait({"type": "chat_started", "stop_id": stop_id})
                shell_executions = active.shell_executions if active is not None else None
                if retry is None:
                    runtime = await _get_runtime(session_id)
                    operation = runtime.run_turn(prompt, analysis=analysis, analysis_dimensions=analysis_dimensions,
                                                 shell_output=shell_output, shell_executions=shell_executions)
                else:
                    runtime, recovery_id = retry
                    operation = runtime.retry_turn(recovery_id, shell_output=shell_output,
                                                   shell_executions=shell_executions)
                async with aclosing(operation) as events:
                    async for event in events:
                        payload = {"type": event.type, **event.data}
                        if event.text or event.type == "text_reset":
                            payload["text"] = event.text
                        if event.type == "error":
                            payload["message"] = event.text
                        if event.tool_name:
                            payload.update(tool_name=event.tool_name, tool_id=event.tool_id,
                                           output=event.tool_output[:4000])
                        if active is not None:
                            if event.type == "tool_start":
                                active.pending_tools[event.data["execution_id"]] = None
                            elif event.type == "tool_done":
                                active.pending_tools.pop(event.data["execution_id"], None)
                        queue.put_nowait(payload)
            except asyncio.CancelledError:
                if active is not None and active.stopping:
                    unconfirmed = []
                    for execution_id, result in active.pending_tools.items():
                        if result is not None:
                            queue.put_nowait(result)
                        if result is None or result["execution"].get("termination_confirmed") is False:
                            unconfirmed.append(execution_id)
                    queue.put_nowait({"type": "chat_stopped", "unconfirmed_execution_ids": unconfirmed})
                raise
            except (RetryUnavailable, PermissionError) as exc:
                queue.put_nowait({"type": "error", "message": str(exc)})
            except Exception:
                logger.exception("网页对话执行失败")
                queue.put_nowait({"type": "error", "message": "会话执行异常，请查看服务端日志。"})
            finally:
                queue.put_nowait(sentinel)

        task = asyncio.create_task(produce())
        if stop_id is not None:
            active = _active_chats[stop_id] = ActiveChat(session_id, task)
        try:
            while True:
                payload = await queue.get()
                if payload is sentinel:
                    break
                yield _sse_event(payload)
        finally:
            subscribers.discard(queue)
            if stop_id is not None:
                _active_chats.pop(stop_id, None)
            if active is not None and active.stopping:
                # 原流断线时也不能再次取消显式停止已启动的清理。
                await asyncio.shield(asyncio.gather(task, return_exceptions=True))
            else:
                if not task.done():
                    task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    return StreamingResponse(event_stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    """为当前页面会话注册通知通道，支持 ping/pong 心跳。"""
    await ws.accept()
    ws_connections.add(ws)
    try:
        while True:
            if await ws.receive_text() == "ping":
                await ws.send_text("pong")
    except WebSocketDisconnect:
        pass
    finally:
        ws_connections.discard(ws)


def _sse_event(data: dict[str, Any]) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


async def _single_event(data: dict[str, Any]) -> AsyncIterator[str]:
    yield _sse_event(data)
