"""运行时与队友生命周期之间传递的轮次交付结果。"""

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class ChildTurnResult:
    status: Literal["answered", "partial", "failed"]
    text: str
