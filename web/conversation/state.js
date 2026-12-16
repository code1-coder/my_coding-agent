// 对话状态只记录运行生命周期；DOM 与后端事件解释留在调用层。
export class ConversationState {
  constructor() {
    this.current = null;
    this.lastOutcome = 'idle';
    this.pendingApprovals = new Set();
    this.listeners = new Set();
  }

  subscribe(listener) {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  get status() {
    if (this.current?.stopping) return 'stopping';
    if (this.pendingApprovals.size) return 'waiting_approval';
    if (!this.current) return this.lastOutcome;
    return 'running';
  }

  get sending() {
    return this.current !== null;
  }

  begin(controller) {
    if (this.current) return null;
    const session = { controller, stopId: null, stopping: false, pending: new Set(),
      streamFailed: false, receivedDone: false, cancelled: false };
    this.current = session;
    this.lastOutcome = 'running';
    this.#notify();
    return session;
  }

  observe(session, event) {
    if (this.current !== session) return;
    if (event.type === 'error') session.streamFailed = true;
    if (event.type === 'chat_started') session.stopId = event.stop_id;
    if (event.type === 'tool_start') session.pending.add(event.execution_id);
    if (event.type === 'tool_done') session.pending.delete(event.execution_id);
    if (event.type === 'chat_stopped') {
      session.receivedDone = true;
      session.cancelled = true;
    }
    if (event.type === 'done') session.receivedDone = true;
  }

  requestStop(session) {
    if (this.current !== session || session.stopping) return false;
    session.stopping = true;
    this.#notify();
    return true;
  }

  stopFailed(session) {
    if (this.current !== session) return false;
    session.stopping = false;
    this.#notify();
    return true;
  }

  setApprovalPending(approvalId, pending) {
    if (pending) this.pendingApprovals.add(approvalId);
    else this.pendingApprovals.delete(approvalId);
    this.#notify();
  }

  finish(session, failed) {
    if (this.current !== session) return false;
    session.streamFailed ||= failed;
    this.lastOutcome = session.streamFailed ? 'failed' : session.cancelled ? 'cancelled' : 'completed';
    this.current = null;
    this.#notify();
    return true;
  }

  #notify() {
    for (const listener of this.listeners) listener(this);
  }
}
