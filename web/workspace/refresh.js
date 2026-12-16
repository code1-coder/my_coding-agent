export function createWorkspaceRefresh({ loadTasks, loadWorkspace, onTasks, onWorkspace, onSync }) {
  let refreshing = null;
  let tasksSignature = '';
  let workspaceSignature = '';

  // 写入后的刷新要等旧请求结束再读取，普通轮询则复用已有请求。
  async function refresh(force = false) {
    if (refreshing) {
      if (!force) return refreshing;
      await refreshing;
      return refresh();
    }
    refreshing = (async () => {
      // 两个接口各自更新成功的快照；任一失败时仍报告同步未完成。
      const [tasks, workspace] = await Promise.allSettled([loadTasks(), loadWorkspace()]);
      if (tasks.status === 'fulfilled') {
        const signature = JSON.stringify(tasks.value);
        if (signature !== tasksSignature) {
          tasksSignature = signature;
          onTasks(tasks.value);
        }
      }
      if (workspace.status === 'fulfilled') {
        const signature = JSON.stringify(workspace.value);
        if (signature !== workspaceSignature) {
          workspaceSignature = signature;
          onWorkspace(workspace.value);
        }
      }
      onSync(tasks.status === 'fulfilled' && workspace.status === 'fulfilled');
    })().finally(() => { refreshing = null; });
    return refreshing;
  }

  return refresh;
}
