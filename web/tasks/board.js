import { renderIcons } from '../icons.js';
import { api, jsonOptions } from '../transport/http.js';

const $ = id => document.getElementById(id);
const statuses = { pending: '待处理', in_progress: '进行中', completed: '已完成' };

export function createTaskBoard({ refreshWorkspace, toast, draftPrompt, escapeHtml }) {
  let tasks = [];
  let filter = 'all';

  function isBlocked(task) {
    return (task.blockedBy || []).some(id => tasks.find(other => other.id === id)?.status !== 'completed');
  }

  function taskRef(task) { return 'TASK-' + String(task.id).split('_').pop().slice(-6).toUpperCase(); }
  function ownerLabel(owner) { return owner === 'manual' ? '我' : owner || '未认领'; }
  function dateLabel(timestamp) {
    if (!Number.isFinite(timestamp)) return '';
    return new Intl.DateTimeFormat('zh-CN', { month: '2-digit', day: '2-digit' }).format(new Date(timestamp * 1000));
  }

  // 任务计数来自完整快照，列内计数与搜索、认领人及依赖筛选保持一致。
  function renderTasks() {
    const visibleTasks = tasks.filter(task => Object.hasOwn(statuses, task.status));
    const query = $('task-search').value.trim().toLocaleLowerCase();
    const filtered = visibleTasks.filter(task => {
      if (filter === 'mine' && task.owner !== 'manual') return false;
      if (filter === 'blocked' && !task.blockedBy?.length) return false;
      return !query || [task.subject, task.description, task.id, task.owner].join(' ').toLocaleLowerCase().includes(query);
    });
    const completed = visibleTasks.filter(task => task.status === 'completed').length;
    const progress = visibleTasks.length ? Math.round(completed / visibleTasks.length * 100) : 0;
    $('nav-task-count').textContent = String(visibleTasks.length);
    $('filter-count').textContent = String(visibleTasks.length);
    $('overview-total').innerHTML = visibleTasks.length + ' <small>个任务</small>';
    $('project-progress').style.width = progress + '%';
    document.querySelector('.progress-track').setAttribute('aria-valuenow', String(progress));
    $('progress-label').textContent = visibleTasks.length ? progress + '% 已完成' : '等待开始';
    for (const status of Object.keys(statuses)) {
      const list = filtered.filter(task => task.status === status);
      $('count-' + status).textContent = String(list.length);
      const empty = {
        pending: ['circle-dashed', '等待新的任务', '把下一步计划放在这里'],
        in_progress: ['clock-3', '专注当下的工作', '认领任务后，在这里追踪进展'],
        completed: ['circle-check', '每一次完成都值得记录', '已完成的任务会归档到这里'],
      }[status];
      $('tasks-' + status).innerHTML = list.length ? list.map(task => {
        const blocked = isBlocked(task);
        const owner = ownerLabel(task.owner);
        return `<button class="task-card ${status}" data-task-id="${escapeHtml(task.id)}" aria-label="查看任务：${escapeHtml(task.subject)}">
          <div class="card-topline"><span class="task-ref">${escapeHtml(taskRef(task))}</span><span class="card-status-label">${blocked && status === 'pending' ? '等待依赖' : statuses[status]}</span></div>
          <h3>${escapeHtml(task.subject)}</h3>${task.description ? '<p>' + escapeHtml(task.description) + '</p>' : ''}
          ${task.blockedBy?.length ? `<span class="dependency-tag ${blocked ? '' : 'clear'}"><i data-icon="${blocked ? 'lock-keyhole' : 'circle-check'}"></i>${blocked ? '前置任务未完成' : '依赖已完成'}</span>` : ''}
          <div class="card-meta"><span class="card-owner"><span class="owner-avatar">${escapeHtml(owner.slice(0, 1).toUpperCase())}</span><span class="owner-name">${escapeHtml(owner)}</span></span><span class="card-date">${escapeHtml(dateLabel(task.completed_at || task.created_at))}</span></div>
        </button>`;
      }).join('') : `<div class="column-empty"><i data-icon="${empty[0]}"></i><h3>${query || filter !== 'all' ? '没有匹配的任务' : empty[1]}</h3><p>${query || filter !== 'all' ? '试试其他关键词或筛选条件' : empty[2]}</p></div>`;
    }
    $('task-list').setAttribute('aria-busy', 'false');
    renderIcons($('task-list'));
    if ($('detail-dialog').open) renderTaskDetail($('task-detail').dataset.taskId);
  }

  function showTaskForm() {
    $('task-form').reset();
    $('task-form-error').hidden = true;
    $('task-dependency').innerHTML = '<option value="">无前置依赖</option>' + tasks.filter(task => task.status !== 'deleted').map(task => `<option value="${escapeHtml(task.id)}">${escapeHtml(task.subject)} · ${escapeHtml(statuses[task.status] || task.status)}</option>`).join('');
    $('task-dialog').showModal();
  }

  async function createTask(event) {
    event.preventDefault();
    if ($('create-task-btn').disabled) return;
    const subject = $('task-subject').value.trim();
    if (!subject) { $('task-subject').focus(); return; }
    $('create-task-btn').disabled = true;
    $('task-form-error').hidden = true;
    try {
      await api('/tasks', jsonOptions('POST', {
        subject, description: $('task-description').value,
        blockedBy: $('task-dependency').value ? [$('task-dependency').value] : [],
      }));
      $('task-dialog').close();
      // 新任务即使不满足先前筛选条件，也立即出现在全部任务中。
      $('task-search').value = '';
      setFilter('all');
      await refreshWorkspace(true);
      toast('任务已创建');
    } catch (error) {
      $('task-form-error').textContent = error.message;
      $('task-form-error').hidden = false;
    } finally { $('create-task-btn').disabled = false; }
  }

  function renderTaskDetail(taskId) {
    const task = tasks.find(item => item.id === taskId);
    if (!task) { $('detail-dialog').close(); return; }
    const blocked = isBlocked(task);
    const dependencies = (task.blockedBy || []).map(id => tasks.find(item => item.id === id));
    $('task-detail').dataset.taskId = taskId;
    $('task-detail').innerHTML = `<div class="modal-header"><div><div class="eyebrow">${escapeHtml(taskRef(task))}</div><h2 id="task-detail-title">${escapeHtml(task.subject)}</h2></div><button class="icon-button" data-close-dialog aria-label="关闭任务详情"><i data-icon="x"></i></button></div>
      <div class="detail-meta"><span><span class="column-dot ${escapeHtml(task.status)}"></span> ${escapeHtml(statuses[task.status] || task.status)}</span><span>负责人：${escapeHtml(ownerLabel(task.owner))}</span><span>创建于 ${escapeHtml(dateLabel(task.created_at))}</span></div>
      <div class="detail-description">${escapeHtml(task.description || '这个任务还没有补充描述。')}</div>
      ${dependencies.length ? '<div class="detail-dependencies">前置任务<ul>' + dependencies.map(dependency => '<li>' + escapeHtml(dependency ? dependency.subject + ' · ' + (statuses[dependency.status] || dependency.status) : '依赖任务不存在') + '</li>').join('') + '</ul></div>' : ''}
      ${blocked ? '<p class="form-help">请先完成前置任务，再开始处理当前任务。</p>' : ''}
      <p class="form-error" id="detail-error" role="alert" hidden></p>
      <div class="modal-footer"><button class="button secondary" id="task-to-ai"><i data-icon="sparkles"></i>交给 AI</button>${task.status === 'pending' ? '<button class="button primary" data-task-action="claim" ' + (blocked || task.owner ? 'disabled' : '') + '>认领并开始</button>' : task.status === 'in_progress' ? '<button class="button primary" data-task-action="complete"><i data-icon="circle-check"></i>完成任务</button>' : '<button class="button secondary" data-close-dialog>关闭</button>'}</div>`;
    renderIcons($('task-detail'));
  }

  async function taskAction(action, button) {
    const taskId = $('task-detail').dataset.taskId;
    button.disabled = true;
    try {
      await api('/tasks/' + encodeURIComponent(taskId), jsonOptions('PATCH', { action }));
      await refreshWorkspace(true);
      toast(action === 'claim' ? '已认领任务，可以开始处理' : '任务已完成');
    } catch (error) {
      $('detail-error').textContent = error.message;
      $('detail-error').hidden = false;
      button.disabled = false;
    }
  }

  function setFilter(nextFilter) {
    filter = nextFilter;
    document.querySelectorAll('[data-filter]').forEach(button => {
      const selected = button.dataset.filter === filter;
      button.classList.toggle('selected', selected);
      button.setAttribute('aria-pressed', String(selected));
    });
    renderTasks();
  }

  function handleClick(target) {
    if (target.dataset.filter) setFilter(target.dataset.filter);
    if (target.dataset.taskId) {
      renderTaskDetail(target.dataset.taskId);
      $('detail-dialog').showModal();
    }
    if (target.classList.contains('add-task') || target.id === 'new-task-btn') showTaskForm();
    if (target.dataset.taskAction) taskAction(target.dataset.taskAction, target);
    if (target.id === 'task-to-ai') {
      const task = tasks.find(item => item.id === $('task-detail').dataset.taskId);
      $('detail-dialog').close();
      if (task) draftPrompt([
        `请处理任务 ${task.id}：${task.subject}`,
        task.description || '',
        '先检查依赖与当前状态；任务尚未认领时使用 claim_task 认领，完成后用 complete_task 更新状态。',
      ].join('\n'));
    }
  }

  $('task-form').addEventListener('submit', createTask);
  $('task-search').addEventListener('input', renderTasks);
  return {
    handleClick,
    update(nextTasks) {
      tasks = nextTasks;
      renderTasks();
    },
  };
}
