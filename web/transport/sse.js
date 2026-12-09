// 对话接口以 UTF-8 发送 JSON 数据帧。网络分片可能落在字符或帧分隔符中间。
export async function readSseEvents(body, onEvent) {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';

  function dispatch(frame) {
    const data = frame.split(/\r?\n/)
      .filter(line => line.startsWith('data:'))
      .map(line => line.slice(5).trimStart())
      .join('\n');
    if (data) onEvent(JSON.parse(data));
  }

  try {
    while (true) {
      const { done, value } = await reader.read();
      buffer += done ? decoder.decode() : decoder.decode(value, { stream: true });
      const frames = buffer.split(/\r?\n\r?\n/);
      buffer = frames.pop();
      for (const frame of frames) dispatch(frame);
      if (done) {
        // 保留末帧缺少空行时的兼容行为。截断的 JSON 仍会进入页面的断流处理。
        if (buffer.trim()) dispatch(buffer);
        return;
      }
    }
  } finally {
    reader.releaseLock();
  }
}
