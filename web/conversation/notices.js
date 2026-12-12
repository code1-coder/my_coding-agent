// 将服务端事件解释为展示数据。按钮时机、会话归属及请求仍由页面控制。
export function describeConversationNotice(event) {
  switch (event.type) {
    case 'analysis_progress':
      return { text: `分析检查点 · 剩余 ${event.remaining_batches} 个读取批次\n${event.text}` };
    case 'iteration_budget_warning':
      return { text: event.text };
    case 'memory_saved':
      return { text: '已将 ' + event.count + ' 条信息保存到项目记忆。', variant: 'success' };
    case 'done': {
      if (event.delivery_status !== 'partial' || !event.budget) return null;
      const { iterations_used: used, iteration_limit: limit, tool_batches: batches, tool_results: counts } = event.budget;
      return {
        text: `部分交付 · ${event.stop_reason}\n轮次 ${used}/${limit}，工具批次 ${batches}，` +
          `成功 ${counts.succeeded}，失败 ${counts.failed}，终止未确认 ${counts.termination_unconfirmed}` +
          (event.recovery_blocked ? '\n' + event.recovery_blocked : ''),
        retry: describeRetry(event),
      };
    }
    case 'warning':
    case 'error':
      return {
        text: event.text || event.message || '执行出现问题，请重试。',
        variant: event.type === 'error' ? 'error' : '',
        partialOutput: event.partial_output,
        agentLabel: event.phase === 'retry_wait' ? '等待重试'
          : event.phase === 'requesting' ? '正在请求模型' : '',
        retry: describeRetry(event),
      };
    default:
      return null;
  }
}

function describeRetry(event) {
  if (!event.recovery_id) return null;
  return {
    id: event.recovery_id,
    label: event.delivery_status === 'partial' ? '继续处理待查事项' : '重试本次请求',
    delay: Math.max(0, event.retry_after_seconds || 0),
  };
}
