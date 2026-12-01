"""自定义规则示例：区域内人数超过阈值且持续 N 秒才算事件。

复制到项目里，注册进 RULES 就能用配置加载：

    from examples.custom_rule import CrowdRule
    core.rules.RULES["crowd"] = CrowdRule
"""

from __future__ import annotations

from typing import Any

from core.rules import Rule, point_in_polygon, scale_polygon
from core.types import RuleResult, Track


class CrowdRule(Rule):
    """ROI 内同类别目标数 >= 阈值并持续 hold_sec 秒 → abnormal。"""

    name = "crowd"

    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        super().__init__(cfg)
        self.labels = set(self.cfg.get("labels") or [])
        self.limit = int(self.cfg.get("limit", 5))
        self.hold_sec = float(self.cfg.get("hold_sec", 3))
        self.polygon = self.cfg.get("polygon") or []
        self._since: float | None = None
        self._last_seen: float | None = None

    def update(self, camera_id: str, tracks: list[Track], ts: float, frame_shape: tuple[int, int]) -> list[RuleResult]:
        h, w = frame_shape
        poly = scale_polygon(self.polygon, w, h) if self.polygon else []
        n = 0
        for t in tracks:
            if self.labels and t.label not in self.labels:
                continue
            d = t.detection
            if poly and not point_in_polygon(d.cx, d.cy, poly):
                continue
            n += 1

        if n < self.limit:
            self._since = None
            self._last_seen = ts
            return []

        if self._since is None:
            self._since = ts
        held = ts - self._since
        if held < self.hold_sec:
            return []

        if not self.can_alert(camera_id, 0, ts):
            return []

        return [
            RuleResult(
                rule=self.name,
                state="abnormal",
                message=f"区域内 {n} 个目标，持续 {held:.1f}s（阈值 {self.limit} 个 / {self.hold_sec:.0f}s）",
                extra={"count": n, "held": round(held, 1)},
            )
        ]
