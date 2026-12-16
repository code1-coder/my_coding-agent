import assert from 'node:assert/strict';
import test from 'node:test';

import { ConversationState } from '../../../web/conversation/index.js';

test('tracks event progress and produces completed, failed, and cancelled outcomes', () => {
  const state = new ConversationState();
  const first = state.begin(new AbortController());
  state.observe(first, { type: 'chat_started', stop_id: 'stop-1' });
  state.observe(first, { type: 'tool_start', execution_id: 'tool-1' });
  state.observe(first, { type: 'done' });
  assert.equal(first.receivedDone, true);
  assert.deepEqual([...first.pending], ['tool-1']);
  state.observe(first, { type: 'tool_done', execution_id: 'tool-1' });
  assert.equal(state.finish(first, false), true);
  assert.equal(state.status, 'completed');

  const second = state.begin(new AbortController());
  state.finish(second, true);
  assert.equal(state.status, 'failed');

  const third = state.begin(new AbortController());
  state.observe(third, { type: 'chat_stopped' });
  state.finish(third, false);
  assert.equal(state.status, 'cancelled');
});

test('ignores stale sessions and allows retrying a failed stop request', () => {
  const state = new ConversationState();
  const first = state.begin(new AbortController());
  assert.equal(state.requestStop(first), true);
  assert.equal(state.status, 'stopping');
  assert.equal(state.requestStop(first), false);
  assert.equal(state.stopFailed(first), true);
  assert.equal(state.status, 'running');
  assert.equal(state.requestStop(first), true);
  state.finish(first, false);
  assert.equal(state.status, 'completed');

  const second = state.begin(new AbortController());
  state.observe(first, { type: 'done' });
  assert.equal(first.receivedDone, false);
  assert.equal(second.receivedDone, false);
  assert.equal(state.finish(first, true), false);
  assert.equal(state.current, second);
});

test('keeps background approval status after the foreground chat ends', () => {
  const state = new ConversationState();
  const approvalUpdates = [];
  state.subscribe(current => approvalUpdates.push(current.status));
  const chat = state.begin(new AbortController());
  state.setApprovalPending('approval-1', true);
  assert.equal(state.status, 'waiting_approval');
  state.finish(chat, false);
  assert.equal(state.status, 'waiting_approval');
  state.setApprovalPending('approval-1', false);
  assert.equal(state.status, 'completed');
  assert.ok(approvalUpdates.includes('waiting_approval'));
});
