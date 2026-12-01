"""核心数据结构：检测框、轨迹、规则判定结果。

框架本身不关心业务类别，`label` 一律是字符串，由配置映射到具体规则。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Detection:
    """单个检测框。坐标是原图像素坐标，左上-右下。"""

    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    label: str = "object"
    track_id: int = 0

    @property
    def w(self) -> float:
        return self.x2 - self.x1

    @property
    def h(self) -> float:
        return self.y2 - self.y1

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2

    @property
    def area(self) -> float:
        return max(0.0, self.w) * max(0.0, self.h)

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (self.x1, self.y1, self.x2, self.y2)


@dataclass
class Track:
    """一条轨迹在当前帧的状态，规则层拿到的是它。"""

    track_id: int
    detection: Detection
    frames_seen: int = 1
    first_ts: float = 0.0
    last_ts: float = 0.0
    state: dict[str, Any] = field(default_factory=dict)

    @property
    def label(self) -> str:
        return self.detection.label


@dataclass
class RuleResult:
    """规则产出的一条判定结果。"""

    rule: str
    state: str  # normal / suspected / abnormal
    message: str = ""
    track_id: int = 0
    snapshot: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def is_abnormal(self) -> bool:
        return self.state == "abnormal"


@dataclass
class FrameResult:
    """单帧处理结果，给 UI 与上层用。"""

    camera_id: str
    index: int
    timestamp: float
    tracks: list[Track] = field(default_factory=list)
    results: list[RuleResult] = field(default_factory=list)
    latency_ms: float = 0.0
