import assert from 'node:assert/strict';
import test from 'node:test';

import { readSseEvents } from '../../../web/transport/sse.js';

function controlledStream() {
  let controller;
  const body = new ReadableStream({ start(value) { controller = value; } });
  return {
    body,
    pushBytes(bytes) { controller.enqueue(bytes); },
    close() { controller.close(); },
  };
}

test('decodes coalesced and split frames, including UTF-8 code points split across chunks', async () => {
  const stream = controlledStream();
  const events = [];
  const pending = readSseEvents(stream.body, event => events.push(event));
  const prefix = new TextEncoder().encode('data: {"text":"');
  const character = new TextEncoder().encode('中');
  stream.pushBytes(new Uint8Array([...prefix, ...character.slice(0, 1)]));
  await Promise.resolve();
  assert.deepEqual(events, []);
  stream.pushBytes(new Uint8Array([...character.slice(1), ...new TextEncoder().encode('文"}\r\n\r\ndata: {"type":"done"}\n\n')]));
  await Promise.resolve();
  assert.deepEqual(events, [{ text: '中文' }, { type: 'done' }]);
  stream.close();
  await pending;
});

test('dispatches a final frame at EOF when its blank line is missing', async () => {
  const events = [];
  const body = new Response('data: {"type":"done"}').body;
  await readSseEvents(body, event => events.push(event));
  assert.deepEqual(events, [{ type: 'done' }]);
});

test('passes malformed JSON to the caller and releases the stream lock', async () => {
  const body = new Response('data: nope\n\n').body;
  await assert.rejects(readSseEvents(body, () => {}), SyntaxError);
  const reader = body.getReader();
  await reader.cancel();
});

test('propagates a stream read failure instead of treating it as a completed response', async () => {
  const failure = new Error('synthetic disconnect');
  const body = new ReadableStream({ start(controller) { controller.error(failure); } });
  await assert.rejects(readSseEvents(body, () => {}), error => error === failure);
});
