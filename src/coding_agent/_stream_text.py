"""单次流式请求的正文缓冲和最终校正。"""

from typing import Literal


class StreamText:
    """只处理文本，调用方负责发布更新和决定是否重试。"""

    def __init__(self) -> None:
        self._pending_whitespace = ""
        self._appended_text = ""

    @property
    def has_submitted_text(self) -> bool:
        """正文送出后，即使最终清空屏幕上的草稿，也不能自动重放。"""
        return bool(self._appended_text)

    def push(self, delta: str) -> str | None:
        """返回可立即追加的增量；正文之前的空白先保留。"""
        if not delta:
            return None
        if not self.has_submitted_text and not delta.strip():
            self._pending_whitespace += delta
            return None
        output = self._pending_whitespace + delta
        self._pending_whitespace = ""
        self._appended_text += output
        return output

    def reconcile(self, final_text: str) -> tuple[Literal["append", "replace"], str] | None:
        """流结束时以完整响应为准，只补差额或一次性替换草稿。"""
        if not self.has_submitted_text:
            if not final_text.strip():
                return None
            self._appended_text = final_text
            return "append", final_text
        if final_text.startswith(self._appended_text):
            suffix = final_text[len(self._appended_text):]
            return ("append", suffix) if suffix else None
        return "replace", final_text if final_text.strip() else ""
