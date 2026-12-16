import assert from 'node:assert/strict';
import test from 'node:test';

import { describeConversationNotice } from '../../../web/conversation/index.js';

test('部分交付显示预算和缺口，只在服务端给出检查点时显示续接入口', () => {
  const event = {
    type: 'done', delivery_status: 'partial', stop_reason: 'max_iterations',
    budget: { iterations_used: 3, iteration_limit: 3, tool_batches: 2,
      tool_results: { succeeded: 2, failed: 1, termination_unconfirmed: 0 } },
  };
  const blocked = describeConversationNotice({ ...event, recovery_blocked: '检查点不可用' });
  assert.equal(blocked.text, '部分交付 · max_iterations\n轮次 3/3，工具批次 2，成功 2，失败 1，终止未确认 0\n检查点不可用');
  assert.equal(blocked.retry, null);

  const usable = describeConversationNotice({ ...event, recovery_id: 'checkpoint' });
  assert.deepEqual(usable.retry, { id: 'checkpoint', label: '继续处理待查事项', delay: 0 });
  assert.equal(describeConversationNotice({ type: 'done', delivery_status: 'complete' }), null);
});

test('断流错误保留未完成标记、等待提示和服务端的重试冷却', () => {
  const result = describeConversationNotice({
    type: 'error', message: '连接中断', phase: 'retry_wait', partial_output: true,
    recovery_id: 'resume', retry_after_seconds: 6,
  });
  assert.deepEqual(result, {
    text: '连接中断', variant: 'error', partialOutput: true, agentLabel: '等待重试',
    retry: { id: 'resume', label: '重试本次请求', delay: 6 },
  });
});
