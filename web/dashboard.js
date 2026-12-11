import { renderIcons } from './icons.js';
import { api, jsonOptions } from './transport/http.js';
import { readSseEvents } from './transport/sse.js';
import { ConversationState } from './conversation/index.js';
import { createTaskBoard } from './tasks/board.js';
import { createWorkspaceRefresh } from './workspace/refresh.js';

const $ = id => document.getElementById(id);
const viewNames = { board: '任务看板', chat: 'AI 对话', memory: '记忆空间', team: '智能体团队' };
const memoryTypes = { user: '用户偏好', feedback: '反馈记录', project: '项目知识', reference: '参考资料' };
const sessionId = sessionStorage.getItem('coding-agent-session') || crypto.randomUUID();
sessionStorage.setItem('coding-agent-session', sessionId);

const state = {
  workspace: null, assistant: null, tools: new Map(), approvals: new Map(),
  wsConnected: false, httpReady: false,
  closing: false, ws: null, reconnect: null, poll: null,
};
const conversation = new ConversationState();
conversation.subscribe(current => {
  $('send-btn').disabled = current.sending;
  $('analysis-mode').disabled = current.sending;
  $('analysis-dimensions').disabled = current.sending;
  $('stop-btn').hidden = !current.current;
  $('stop-btn').disabled = current.status === 'stopping';
});

// 所有动态文本先转义；模型输出、任务名称与记忆内容均不能作为 HTML 执行。
function escapeHtml(value) {
  return String(value ?? '').replace(/[&<>"']/g, char => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
  })[char]);
}

let toastTimer;
function toast(text) {
  $('toast').textContent = text;
  $('toast').hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { $('toast').hidden = true; }, 3500);
}

function navigate(view) {
  if (!viewNames[view]) view = 'board';
  document.body.dataset.view = view;
  for (const name of ['board', 'memory', 'team']) $(name + '-view').hidden = name !== view;
  document.querySelectorAll('[data-nav]').forEach(button => {
    const active = button.dataset.nav === view;
    button.classList.toggle('active', active);
    if (active) button.setAttribute('aria-current', 'page');
    else button.removeAttribute('aria-current');
  });
  $('breadcrumb-page').textContent = viewNames[view];
  closeAssistant();
  if (view === 'chat') {
    $('chat-nav-dot').hidden = true;
    setTab('conversation');
  }
}

function openAssistant() {
  if (document.body.dataset.view !== 'chat' && matchMedia('(max-width: 1050px)').matches) {
    document.body.classList.add('chat-open');
    $('chat-backdrop').hidden = false;
    $('workspace').inert = true;
  }
  $('assistant-toggle').setAttribute('aria-expanded', 'true');
}

function closeAssistant() {
  document.body.classList.remove('chat-open');
  $('chat-backdrop').hidden = true;
  $('workspace').inert = false;
  $('assistant-toggle').setAttribute('aria-expanded', 'false');
}

function setTab(tab, focus = false) {
  for (const name of ['conversation', 'activity']) {
    const active = name === tab;
    $(name + '-tab').setAttribute('aria-selected', String(active));
    $(name + '-tab').tabIndex = active ? 0 : -1;
    $(name + '-panel').hidden = !active;
  }
  if (focus) $(tab + '-tab').focus();
}

function draftPrompt(prompt) {
  openAssistant();
  setTab('conversation');
  $('prompt-input').value = prompt;
  $('prompt-input').focus();
}

function renderMemories() {
  const memories = state.workspace?.memories || [];
  const query = $('memory-search').value.trim().toLocaleLowerCase();
  const opened = new Set([...$('memory-list').querySelectorAll('details[open]')].map(row => row.dataset.filename));
  $('memory-count').textContent = memories.length + ' 条记忆';
  const filtered = memories.filter(item => [item.name, item.description, item.body].join(' ').toLocaleLowerCase().includes(query));
  $('memory-list').innerHTML = filtered.length ? filtered.map(item => `<details class="memory-row" data-filename="${escapeHtml(item.filename)}" ${opened.has(item.filename) ? 'open' : ''}>
    <summary><span class="memory-type-icon"><i data-icon="brain"></i></span><div class="memory-title"><strong>${escapeHtml(item.name)}</strong><p>${escapeHtml(item.description)}</p></div><span class="memory-type">${escapeHtml(memoryTypes[item.type] || item.type)}</span><i data-icon="chevron-right"></i></summary>
    <div class="memory-body">${escapeHtml(item.body)}<div class="memory-file">${escapeHtml(item.filename)}</div></div></details>`).join('')
    : `<div class="simple-empty"><i data-icon="brain"></i><h3>${query ? '没有找到相关记忆' : '让协作从了解你开始'}</h3><p>${query ? '试试其他关键词。' : '在对话中告诉助手“记住我的偏好”。<br>保存成功后，记忆会显示在这里。'}</p></div>`;
  renderIcons($('memory-list'));
}

function renderWorkspace(snapshot) {
  state.workspace = snapshot;
  $('sidebar-project').textContent = snapshot.project;
  $('top-project').textContent = snapshot.project;
  $('model-name').textContent = snapshot.model;
  $('model-name').title = snapshot.model;
  $('workspace-path').textContent = snapshot.workdir;
  const totalTokens = snapshot.usage.input_tokens + snapshot.usage.output_tokens;
  $('usage-label').textContent = totalTokens ? new Intl.NumberFormat('zh-CN', { notation: 'compact' }).format(totalTokens) + ' tokens' : '上下文就绪';
  renderMemories();
  $('team-list').innerHTML = snapshot.team.map(agent => `<article class="team-row"><span class="team-avatar"><i data-icon="${agent.name === 'lead' ? 'sparkles' : 'bot'}"></i></span><div class="team-content"><h3>${escapeHtml(agent.name === 'lead' ? '主智能体' : agent.name)}</h3><p>${escapeHtml(agent.name === 'lead' ? '任务规划、代码执行与团队协调' : agent.role)}</p></div><span class="team-state ${agent.state === 'idle' ? '' : 'working'}"><span class="status-dot ${agent.state === 'idle' ? '' : 'purple'}"></span>${({ idle: '准备就绪', working: '执行中', active: '活跃' })[agent.state] || '活跃'}</span></article>`).join('');
  renderIcons($('team-list'));
}

function updateConnection() {
  const online = state.wsConnected && state.httpReady;
  $('connection-status').classList.toggle('offline', !online);
  $('connection-status').lastElementChild.textContent = online ? '已连接' : '重新连接中';
}

function scrollChat(force = false) {
  const panel = $('conversation-panel');
  // 用户向上查看历史时不强制拉回；发送新输入时才主动滚动到底部。
  if (force || panel.scrollHeight - panel.scrollTop - panel.clientHeight < 160) panel.scrollTop = panel.scrollHeight;
}

function appendMessage(role, text, variant = '') {
  $('chat-welcome').hidden = true;
  const node = document.createElement('div');
  node.className = 'message ' + role + (variant ? ' ' + variant : '');
  node.innerHTML = (role === 'system' ? '' : `<div class="role">${role === 'assistant' ? '<i data-icon="sparkles"></i>AI 助手' : '你'}</div>`) + '<div class="content"></div>';
  node.querySelector('.content').textContent = text;
  $('chat-area').appendChild(node);
  renderIcons(node);
  scrollChat();
  return node;
}

// 完成后以安全的 DOM 节点展示代码块；不把模型文本交给 innerHTML。
function finishAssistant(node) {
  if (!node) return;
  node.classList.add('finished');
  const content = node.querySelector('.content');
  const raw = content.textContent;
  const parts = raw.split(/```([^\n`]*)\n([\s\S]*?)```/g);
  content.replaceChildren();
  for (let index = 0; index < parts.length; index += 3) {
    content.append(document.createTextNode(parts[index]));
    if (index + 2 < parts.length) {
      const pre = document.createElement('pre');
      if (parts[index + 1].trim()) {
        const language = document.createElement('span');
        language.className = 'code-language';
        language.textContent = parts[index + 1].trim();
        pre.append(language);
      }
      const code = document.createElement('code');
      code.textContent = parts[index + 2];
      pre.append(code);
      content.append(pre);
    }
  }
  if (raw.trim()) {
    const copy = document.createElement('button');
    copy.className = 'message-copy';
    copy.textContent = '复制回复';
    copy.onclick = () => navigator.clipboard.writeText(raw).then(() => toast('回复已复制')).catch(() => toast('无法访问剪贴板，请手动选择文本复制'));
    node.append(copy);
  }
}

function setAgentState(label, working = false) {
  if (conversation.status === 'stopping') {
    label = '正在停止';
    working = true;
  } else if (conversation.status === 'waiting_approval') {
    label = '等待你的审批';
    working = true;
  }
  $('agent-state').innerHTML = `<span class="status-dot ${working ? 'purple' : ''}"></span>` + escapeHtml(label);
}

function activityCount() {
  $('activity-count').textContent = String($('activity-list').querySelectorAll('.tool-call').length);
}

// SSE 与 WebSocket 可能同时送达；按每次执行的唯一 ID 合并状态，防止记录重复。
function updateTool(data, finished = false) {
  const key = data.execution_id || (data.agent || 'lead') + ':' + data.tool_id;
  let card = state.tools.get(key);
  if (!card) {
    $('activity-empty')?.remove();
    card = document.createElement('div');
    card.className = 'tool-call';
    card.innerHTML = `<div class="tool-header"><button class="tool-summary" aria-expanded="false"><i data-icon="wrench"></i><span class="name"></span><span class="tool-state">执行中</span><i data-icon="chevron-right"></i></button></div><div class="details"></div>`;
    card.querySelector('.name').textContent = data.tool_name || '工具调用';
    card.querySelector('.details').textContent = JSON.stringify(data.input || {}, null, 2);
    card.querySelector('button').onclick = () => {
      const opened = card.classList.toggle('open');
      card.querySelector('button').setAttribute('aria-expanded', String(opened));
    };
    $('activity-list').append(card);
    state.tools.set(key, card);
    renderIcons(card);
    activityCount();
  }
  if (finished) {
    const stopped = data.execution?.cancelled === true && data.execution?.termination_confirmed === true;
    const unconfirmed = data.execution?.termination_confirmed === false;
    const beforeStart = data.execution?.failure_stage === 'cancelled_before_start';
    card.dataset.finished = 'true';
    card.classList.toggle('failed', !stopped && !beforeStart && (unconfirmed || data.is_error === true));
    card.classList.toggle('done', stopped || beforeStart || (!unconfirmed && !data.is_error));
    card.querySelector('.tool-state').textContent = stopped ? '已确认终止'
      : beforeStart ? '已取消，未启动' : unconfirmed ? '终止未确认' : data.is_error ? '执行失败' : '已完成';
    if (data.execution?.exit_code != null) {
      card.querySelector('.tool-state').textContent += ' · 退出码 ' + data.execution.exit_code;
    }
    card.querySelector('.shell-output')?.remove();
    card.querySelector('.stop-shell')?.remove();
    card.querySelector('.details').textContent = data.execution && Object.keys(data.execution).length
      ? JSON.stringify({ ...data.execution, output: data.output }, null, 2)
      : data.output || '工具执行结束。';
  }
}

function addShellStop(chat, executionId) {
  const card = state.tools.get(executionId);
  if (!card || card.dataset.finished) return;
  const button = document.createElement('button');
  button.type = 'button';
  button.className = 'stop-shell secondary';
  button.textContent = '停止命令';
  button.hidden = chat.stopping;
  card.querySelector('.tool-header').append(button);
  button.addEventListener('click', async () => {
    if (conversation.current !== chat || chat.stopping || !chat.pending.has(executionId)) return;
    button.disabled = true;
    showPendingStop([executionId], '正在停止');
    try {
      await api('/chat/' + encodeURIComponent(chat.stopId) + '/tools/' + encodeURIComponent(executionId) + '/stop',
        jsonOptions('POST', { session_id: sessionId }));
    } catch (error) {
      if (conversation.current !== chat || card.dataset.finished) return;
      button.disabled = false;
      if (!chat.stopping) {
        showPendingStop([executionId], '执行中');
        toast(error.message);
      }
    }
  });
}

function showPendingStop(executionIds, label) {
  for (const id of executionIds) {
    const card = state.tools.get(id);
    if (card && !card.dataset.finished) card.querySelector('.tool-state').textContent = label;
  }
}

function appendShellOutput(data) {
  const card = state.tools.get(data.execution_id);
  if (!card || card.dataset.finished || (data.stream !== 'stdout' && data.stream !== 'stderr')) return;
  let preview = card.querySelector('.shell-output');
  if (!preview) {
    preview = document.createElement('div');
    preview.className = 'details shell-output';
    card.append(preview);
  }
  let stream = preview.querySelector('.' + data.stream);
  if (!stream) {
    stream = document.createElement('div');
    stream.className = data.stream;
    stream.textContent = data.stream + '\n';
    preview.append(stream);
  }
  stream.append(document.createTextNode(data.output));
}

function showApproval(data) {
  if (state.approvals.has(data.approval_id)) return;
  const card = document.createElement('section');
  card.className = 'approval-card';
  card.innerHTML = `<div class="approval-title"><i data-icon="shield-check"></i><span>操作需要你的批准</span></div><p></p><pre></pre><div class="approval-note">120 秒内未处理将自动拒绝。</div><div class="approval-actions"><button class="button allow">允许</button><button class="button deny">拒绝</button></div>`;
  card.querySelector('p').textContent = data.tool_name + ' · ' + (data.reason || '请确认是否允许执行');
  card.querySelector('pre').textContent = JSON.stringify(data.input || {}, null, 2);
  const entry = { card, data, state: 'pending', choice: null };
  conversation.setApprovalPending(data.approval_id, true);
  // 审批结束由后端通知；通知断开时，按钮也不会超过服务端的审批时限。
  entry.expiry = setTimeout(() => finishApproval(data.approval_id), 120000);
  state.approvals.set(data.approval_id, entry);
  card.querySelector('.allow').onclick = () => submitApproval(data.approval_id, true);
  card.querySelector('.deny').onclick = () => submitApproval(data.approval_id, false);
  $('approval-tray').append(card);
  $('approval-tray').hidden = false;
  $('chat-nav-dot').hidden = false;
  setAgentState('等待你的审批', true);
  renderIcons(card);
  openAssistant();
}

function finishApproval(approvalId) {
  const entry = state.approvals.get(approvalId);
  if (!entry || entry.state === 'finished') return;
  entry.state = 'finished';
  conversation.setApprovalPending(approvalId, false);
  clearTimeout(entry.expiry);
  entry.card.remove();
  $('approval-tray').hidden = !$('approval-tray').children.length;
  $('activity-empty')?.remove();
  const record = document.createElement('div');
  record.className = 'tool-call open';
  record.innerHTML = '<div class="tool-summary"><i data-icon="shield-check"></i><span class="name"></span><span class="tool-state"></span></div><div class="details"></div>';
  record.querySelector('.name').textContent = entry.data.tool_name;
  record.querySelector('.tool-state').textContent = entry.choice === true ? '已允许' : entry.choice === false ? '已拒绝' : '审批已结束';
  record.querySelector('.details').textContent = JSON.stringify(entry.data.input || {}, null, 2);
  entry.record = record;
  $('activity-list').append(record);
  renderIcons(record);
  activityCount();
  setAgentState(conversation.sending ? '正在处理' : '准备就绪', conversation.sending);
}

async function submitApproval(approvalId, approved) {
  const entry = state.approvals.get(approvalId);
  if (!entry || entry.state !== 'pending') return;
  entry.card.querySelectorAll('button').forEach(button => { button.disabled = true; });
  try {
    await api('/approvals/' + encodeURIComponent(approvalId), jsonOptions('POST', { session_id: sessionId, approved }));
    entry.choice = approved;
    finishApproval(approvalId);
    if (entry.record) entry.record.querySelector('.tool-state').textContent = approved ? '已允许' : '已拒绝';
  } catch (error) {
    if (entry.state === 'pending') {
      entry.card.querySelector('.approval-note').textContent = error.message;
      entry.card.querySelectorAll('button').forEach(button => { button.disabled = false; });
    } else toast(error.message);
  }
}

function addRetryButton(node, data) {
  const button = document.createElement('button');
  button.type = 'button';
  button.className = 'button secondary retry-request';
  const icon = document.createElement('i');
  icon.dataset.icon = 'refresh-cw';
  button.append(icon, document.createTextNode(data.delivery_status === 'partial' ? '继续处理待查事项' : '重试本次请求'));
  node.append(button);
  renderIcons(node);
  const delay = Math.max(0, data.retry_after_seconds || 0);
  const readyAt = Date.now() + delay * 1000;
  button.disabled = true;
  button.title = delay ? '模型服务要求冷却' : '等待本轮结束';
  const enable = () => {
    if (!button.isConnected) return;
    if (conversation.sending || Date.now() < readyAt) {
      setTimeout(enable, 500);
      return;
    }
    button.disabled = false;
    button.title = '';
  };
  enable();
  button.addEventListener('click', () => send(data.recovery_id));
}

function handleEvent(data) {
  const content = state.assistant?.querySelector('.content');
  if (data.type === 'text_delta' && content) {
    content.textContent += data.text || '';
    setAgentState('正在回复', true);
  } else if (data.type === 'text_reset' && content) content.textContent = data.text || '';
  else if (data.type === 'tool_start' || data.type === 'tool_use') {
    updateTool(data);
    if (conversation.sending) setAgentState('正在执行工具', true);
  } else if (data.type === 'tool_output_delta') {
    appendShellOutput(data);
  } else if (data.type === 'tool_done') {
    updateTool(data, true);
  } else if (data.type === 'analysis_progress') {
    appendMessage('system', `分析检查点 · 剩余 ${data.remaining_batches} 个读取批次\n${data.text}`);
  } else if (data.type === 'iteration_budget_warning') {
    appendMessage('system', data.text);
  } else if (data.type === 'done' && data.delivery_status === 'partial' && data.budget) {
    const { iterations_used: used, iteration_limit: limit, tool_batches: batches, tool_results: counts } = data.budget;
    const node = appendMessage('system', `部分交付 · ${data.stop_reason}\n轮次 ${used}/${limit}，工具批次 ${batches}，` +
      `成功 ${counts.succeeded}，失败 ${counts.failed}，终止未确认 ${counts.termination_unconfirmed}` +
      (data.recovery_blocked ? '\n' + data.recovery_blocked : ''));
    if (data.recovery_id) addRetryButton(node, data);
  } else if (data.type === 'memory_saved') {
    appendMessage('system', '已将 ' + data.count + ' 条信息保存到项目记忆。', 'success');
  } else if (data.type === 'warning' || data.type === 'error') {
    const node = appendMessage('system', data.text || data.message || '执行出现问题，请重试。', data.type === 'error' ? 'error' : '');
    if (data.partial_output && content?.textContent) {
      state.assistant.querySelector('.role').append('（输出未完成）');
    }
    if (data.phase === 'retry_wait') setAgentState('等待重试', true);
    if (data.phase === 'requesting') setAgentState('正在请求模型', true);
    if (data.recovery_id) addRetryButton(node, data);
  } else if (data.type === 'approval_required') showApproval(data);
  else if (data.type === 'approval_finished') finishApproval(data.approval_id);
  scrollChat();
}

async function requestStop(chat) {
  try {
    const response = await fetch('/chat/' + encodeURIComponent(chat.stopId) + '/stop',
      jsonOptions('POST', { session_id: sessionId }));
    // 对话可能刚正常结束，由原事件流给出最终状态。
    if (!response.ok && response.status !== 404) throw new Error('停止请求失败');
  } catch (error) {
    if (!conversation.stopFailed(chat)) return;
    for (const id of chat.pending) {
      const button = state.tools.get(id)?.querySelector('.stop-shell');
      if (button) button.hidden = false;
      if (!button?.disabled) showPendingStop([id], '执行中');
    }
    setAgentState('等待本轮结束', true);
    appendMessage('system', '无法确认停止请求是否送达，可以重试。', 'error');
  }
}

function stopChat() {
  const chat = conversation.current;
  if (!conversation.requestStop(chat)) return;
  setAgentState('正在停止', true);
  showPendingStop(chat.pending, '正在停止');
  for (const id of chat.pending) {
    const button = state.tools.get(id)?.querySelector('.stop-shell');
    if (button) button.hidden = true;
  }
  if (chat.stopId) void requestStop(chat);
}

async function send(recoveryId = null) {
  const prompt = $('prompt-input').value.trim();
  if ((!prompt && !recoveryId) || conversation.sending) return;
  const mode = $('analysis-mode').checked ? 'analysis' : 'default';
  const payload = recoveryId ? { recovery_id: recoveryId } : { prompt, mode };
  if (!recoveryId && mode === 'analysis') {
    payload.analysis_dimensions = [...$('analysis-dimensions').querySelectorAll('input:checked')].map(input => input.value);
    if (!payload.analysis_dimensions.length) {
      toast('请选择至少一个必查维度。');
      return;
    }
  }
  const readyButtons = document.querySelectorAll('.retry-request:not(:disabled)');
  readyButtons.forEach(button => { button.disabled = true; });
  const chat = conversation.begin(new AbortController());
  if (!recoveryId) $('prompt-input').value = '';
  openAssistant();
  setTab('conversation');
  if (!recoveryId) appendMessage('user', prompt);
  state.assistant = appendMessage('assistant', '');
  const assistant = state.assistant;
  scrollChat(true);
  setAgentState('正在思考', true);
  const consume = event => {
    conversation.observe(chat, event);
    if (event.type === 'chat_started') {
      if (chat.stopping) void requestStop(chat);
    } else if (event.type === 'chat_stopped') {
      const unconfirmed = event.unconfirmed_execution_ids;
      showPendingStop(unconfirmed, '终止未确认');
      appendMessage('system', unconfirmed.length ? '本轮已取消，部分工具终止未确认。' : '本轮已取消。',
        unconfirmed.length ? 'error' : '');
    }
    handleEvent(event);
    if (event.type === 'tool_start') {
      if (chat.stopId && event.stoppable) addShellStop(chat, event.execution_id);
      if (chat.stopping) showPendingStop([event.execution_id], '正在停止');
    }
  };
  try {
    const response = await fetch(recoveryId ? '/chat/retry' : '/chat', {
      ...jsonOptions('POST', { ...payload, session_id: sessionId, stop_confirmation: true, shell_output: true }),
      signal: chat.controller.signal,
    });
    if (!response.ok) {
      const error = await response.json().catch(() => null);
      conversation.observe(chat, { type: 'error' });
      appendMessage('system', error?.detail || '聊天请求失败（' + response.status + '）', 'error');
      return;
    }
    // 选择只用于这次新请求；续接使用服务端的原检查点。
    if (payload.analysis_dimensions) {
      $('analysis-dimensions').querySelectorAll('input').forEach(input => { input.checked = true; });
    }
    document.querySelectorAll('.retry-request').forEach(button => button.remove());
    await readSseEvents(response.body, consume);
    if (!chat.receivedDone && !chat.streamFailed) throw new Error('响应提前中断，请重试或检查连接。');
  } catch (error) {
    conversation.observe(chat, { type: 'error' });
    if (!state.closing) {
      showPendingStop(chat.pending, '终止未确认');
      appendMessage('system', '连接出现问题：' + error.message, 'error');
    }
  } finally {
    // 后端分别结束每项审批；主对话结束不能移除后台队友仍在等待的审批。
    const failed = chat.streamFailed;
    for (const id of chat.pending) state.tools.get(id)?.querySelector('.stop-shell')?.remove();
    finishAssistant(assistant);
    state.assistant = null;
    conversation.finish(chat, failed);
    readyButtons.forEach(button => { button.disabled = false; });
    setAgentState(failed ? '本轮已结束' : '准备就绪');
    await refreshWorkspace(true);
    scrollChat();
  }
}

function connectWs() {
  if (state.closing) return;
  const protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
  const socket = new WebSocket(protocol + '//' + location.host + '/ws?session_id=' + encodeURIComponent(sessionId));
  state.ws = socket;
  socket.onopen = () => { state.wsConnected = true; updateConnection(); };
  socket.onmessage = event => {
    if (event.data === 'pong') return;
    try { handleEvent(JSON.parse(event.data)); } catch { toast('收到无法识别的通知，将在下次同步时更新。'); }
  };
  socket.onclose = () => {
    state.wsConnected = false;
    updateConnection();
    if (!state.closing) state.reconnect = setTimeout(connectWs, 3000);
  };
}

const refreshWorkspace = createWorkspaceRefresh({
  loadTasks: async () => (await api('/tasks')).tasks,
  loadWorkspace: () => api('/workspace?session_id=' + encodeURIComponent(sessionId)),
  onTasks: tasks => taskBoard.update(tasks),
  onWorkspace: renderWorkspace,
  onSync(ready) {
    state.httpReady = ready;
    $('data-error').hidden = ready;
    if (ready) $('sync-time').textContent = '已同步 ' + new Date().toLocaleTimeString('zh-CN', { hour: '2-digit', minute: '2-digit' });
    updateConnection();
  },
});
const taskBoard = createTaskBoard({ refreshWorkspace, toast, draftPrompt, escapeHtml });

// 将可见控件绑定到真实行为；事件委托也覆盖后续刷新的任务与弹窗。
document.addEventListener('click', event => {
  const target = event.target.closest('button, a');
  if (!target) return;
  if (target.dataset.nav) location.hash = target.dataset.nav;
  taskBoard.handleClick(target);
  if (target.dataset.prompt) draftPrompt(target.dataset.prompt);
  if (target.hasAttribute('data-close-dialog')) target.closest('dialog').close();
});
$('memory-search').addEventListener('input', renderMemories);
$('send-btn').addEventListener('click', () => send());
$('analysis-dimensions').hidden = !$('analysis-mode').checked;
$('analysis-mode').addEventListener('change', event => {
  $('analysis-dimensions').hidden = !event.currentTarget.checked;
});
$('stop-btn').addEventListener('click', stopChat);
$('prompt-input').addEventListener('keydown', event => {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) { event.preventDefault(); send(); }
});
$('assistant-toggle').onclick = () => {
  if (document.body.classList.contains('chat-open')) closeAssistant();
  else { openAssistant(); $('prompt-input').focus(); }
};
$('close-chat').onclick = () => { closeAssistant(); $('assistant-toggle').focus(); };
$('chat-backdrop').onclick = closeAssistant;
$('team-ask-btn').onclick = () => draftPrompt('请根据我的目标安排智能体协作。先确认任务范围，再按需要创建队友并分配任务。我的目标是：');
$('workspace-info').onclick = () => $('workspace-dialog').showModal();
$('refresh-btn').onclick = async () => { await refreshWorkspace(); toast(state.httpReady ? '工作空间已同步' : '同步失败，请检查服务连接'); };
for (const name of ['conversation', 'activity']) {
  $(name + '-tab').onclick = () => setTab(name);
  $(name + '-tab').addEventListener('keydown', event => {
    if (['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) {
      event.preventDefault();
      setTab(event.key === 'Home' ? 'conversation' : event.key === 'End' ? 'activity' : name === 'conversation' ? 'activity' : 'conversation', true);
    }
  });
}
document.addEventListener('keydown', event => {
  if (event.key === 'Escape' && !document.querySelector('dialog[open]')) closeAssistant();
});
window.addEventListener('hashchange', () => navigate(location.hash.slice(1)));
matchMedia('(min-width: 1051px)').addEventListener('change', event => { if (event.matches) closeAssistant(); });
window.addEventListener('pagehide', () => {
  state.closing = true;
  clearTimeout(state.reconnect);
  clearTimeout(state.poll);
  conversation.current?.controller.abort();
  state.ws?.close();
});

renderIcons();
navigate(location.hash.slice(1));
setTab('conversation');
connectWs();
async function poll() {
  await refreshWorkspace();
  if (!state.closing) state.poll = setTimeout(poll, 5000);
}
poll();
