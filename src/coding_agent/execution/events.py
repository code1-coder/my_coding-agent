"""执行层共享事件。"""

from typing import Any


class LoopEvent:
    """智能体循环发出的文本、工具和运行状态事件。"""

    def __init__(
        self,
        type: str,
        text: str = "",
        tool_name: str = "",
        tool_id: str = "",
        tool_output: str = "",
        data: dict[str, Any] | None = None,
    ) -> None:
        self.type = type
        self.text = text
        self.tool_name = tool_name
        self.tool_id = tool_id
        self.tool_output = tool_output
        self.data = data or {}
