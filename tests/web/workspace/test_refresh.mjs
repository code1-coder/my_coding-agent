import assert from 'node:assert/strict';
import test from 'node:test';
import { createWorkspaceRefresh } from '../../../web/workspace/refresh.js';

test('轮询共用请求，写入后的刷新等待旧快照再读取', async () => {
  const pending = Promise.withResolvers();
  const snapshots = [];
  let loads = 0;
  const refresh = createWorkspaceRefresh({
    loadTasks: () => ++loads === 1 ? pending.promise : Promise.resolve([{ id: 'new' }]),
    loadWorkspace: async () => ({ project: 'demo' }),
    onTasks: tasks => snapshots.push(tasks),
    onWorkspace() {},
    onSync() {},
  });

  const first = refresh();
  const poll = refresh();
  const afterWrite = refresh(true);
  assert.equal(loads, 1);
  pending.resolve([]);
  await Promise.all([first, poll, afterWrite]);
  assert.deepEqual(snapshots, [[], [{ id: 'new' }]]);
  assert.equal(loads, 2);
});

test('一侧失败时应用另一侧的新快照，恢复时不重绘未变化的快照', async () => {
  const updates = [];
  let offline = true;
  const refresh = createWorkspaceRefresh({
    loadTasks: async () => [{ id: 'task' }],
    async loadWorkspace() {
      if (offline) throw new Error('workspace offline');
      return { project: 'demo' };
    },
    onTasks: tasks => updates.push(['tasks', tasks]),
    onWorkspace: workspace => updates.push(['workspace', workspace]),
    onSync: ready => updates.push(['ready', ready]),
  });

  await refresh();
  offline = false;
  await refresh();
  assert.deepEqual(updates, [
    ['tasks', [{ id: 'task' }]], ['ready', false],
    ['workspace', { project: 'demo' }], ['ready', true],
  ]);
});
