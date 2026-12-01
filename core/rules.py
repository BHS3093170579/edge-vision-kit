"""规则层：只认「轨迹」，不认模型。

每条规则实现 `update(tracks, ts, ctx) -> list[RuleResult]`，
返回 normal 以外的状态才会进事件队列。

内置两条示例规则，够用来演示扩展方式：

- RegionRule：某类目标在 ROI 内累计停留超过 N 秒 → abnormal
- CountRule：画面里某类目标数量超过阈值 → abnormal

新增规则只需继承 Rule 并实现 update()，然后在配置里注册名字。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .types import Detection, RuleResult, Track


# ---------------------------------------------------------------- 几何工具
def point_in_polygon(x: float, y: float, poly: list[tuple[float, float]]) -> bool:
    """射线法判断点是否在多边形内。poly 为归一化坐标 0~1。"""
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            xin = (x2 - x1) * (y - y1) / (y2 - y1 + 1e-9) + x1
            if x < xin:
                inside = not inside
    return inside


def scale_polygon(poly: list[list[float]], w: int, h: int) -> list[tuple[float, float]]:
    return [(p[0] * w, p[1] * h) for p in poly]


# ---------------------------------------------------------------- 规则基类
class Rule:
    """规则基类。子类实现 update()。"""

    name = "base"

    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        self.cfg: dict[str, Any] = cfg or {}
        self.cooldown = float(self.cfg.get("cooldown_sec", 30))
        self._last_alert: dict[tuple[str, int], float] = {}

    def reset(self) -> None:
        self._last_alert.clear()

    def can_alert(self, camera_id: str, track_id: int, ts: float) -> bool:
        """同一目标在冷却期内不重复报。"""
        key = (camera_id, track_id)
        last = self._last_alert.get(key, -1e9)
        if ts - last < self.cooldown:
            return False
        self._last_alert[key] = ts
        return True

    def update(self, camera_id: str, tracks: list[Track], ts: float, frame_shape: tuple[int, int]) -> list[RuleResult]:
        raise NotImplementedError


# ---------------------------------------------------------------- 区域停留
class RegionRule(Rule):
    """目标在 ROI 内累计停留超过 dwell_sec → abnormal。

    配置示例::

        - name: region
          labels: ["person"]
          dwell_sec: 10
          polygon: [[0.2,0.2],[0.8,0.2],[0.8,0.9],[0.2,0.9]]
    """

    name = "region"

    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        super().__init__(cfg)
        self.labels = set(self.cfg.get("labels") or [])
        self.dwell_sec = float(self.cfg.get("dwell_sec", 10))
        self.polygon = self.cfg.get("polygon") or []
        self._acc: dict[tuple[str, int], float] = {}
        self._last_ts: dict[tuple[str, int], float] = {}

    def reset(self) -> None:
        super().reset()
        self._acc.clear()
        self._last_ts.clear()

    def update(self, camera_id: str, tracks: list[Track], ts: float, frame_shape: tuple[int, int]) -> list[RuleResult]:
        if not self.polygon:
            return []
        h, w = frame_shape
        poly = scale_polygon(self.polygon, w, h)
        results: list[RuleResult] = []
        seen: set[int] = set()

        for t in tracks:
            if self.labels and t.label not in self.labels:
                continue
            d: Detection = t.detection
            key = (camera_id, t.track_id)
            seen.add(t.track_id)
            if not point_in_polygon(d.cx, d.cy, poly):
                self._acc[key] = 0.0
                self._last_ts[key] = ts
                continue

            dt = ts - self._last_ts.get(key, ts)
            dt = min(max(dt, 0.0), 2.0)  # 断流后不要一次补太大
            self._last_ts[key] = ts
            self._acc[key] = self._acc.get(key, 0.0) + dt
            seconds = self._acc[key]

            if seconds >= self.dwell_sec and self.can_alert(camera_id, t.track_id, ts):
                results.append(
                    RuleResult(
                        rule=self.name,
                        state="abnormal",
                        message=f"目标 {t.label} 在区域内停留 {seconds:.0f}s（阈值 {self.dwell_sec:.0f}s）",
                        track_id=t.track_id,
                        extra={"seconds": round(seconds, 1)},
                    )
                )
            elif seconds >= self.dwell_sec * 0.5:
                results.append(
                    RuleResult(
                        rule=self.name,
                        state="suspected",
                        message=f"停留 {seconds:.0f}s",
                        track_id=t.track_id,
                    )
                )

        for key in list(self._acc):
            if key[0] == camera_id and key[1] not in seen:
                self._acc[key] = max(0.0, self._acc[key] - 1.0)

        return results


# ---------------------------------------------------------------- 数量阈值
class CountRule(Rule):
    """画面内某类目标数量超阈值 → abnormal。

    配置示例::

        - name: count
          labels: ["car"]
          max_count: 5
    """

    name = "count"

    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        super().__init__(cfg)
        self.labels = set(self.cfg.get("labels") or [])
        self.max_count = int(self.cfg.get("max_count", 5))

    def update(self, camera_id: str, tracks: list[Track], ts: float, frame_shape: tuple[int, int]) -> list[RuleResult]:
        n = sum(1 for t in tracks if not self.labels or t.label in self.labels)
        if n > self.max_count and self.can_alert(camera_id, 0, ts):
            return [
                RuleResult(
                    rule=self.name,
                    state="abnormal",
                    message=f"画面内 {n} 个目标，超过阈值 {self.max_count}",
                    extra={"count": n},
                )
            ]
        return []


RULES: dict[str, type[Rule]] = {
    "region": RegionRule,
    "count": CountRule,
}


def build_rules(cfgs: list[dict[str, Any]]) -> list[Rule]:
    """按配置构建规则实例，未注册的名字直接报错，避免静默失效。"""
    rules: list[Rule] = []
    for c in cfgs or []:
        kind = c.get("name")
        cls = RULES.get(kind)
        if cls is None:
            raise KeyError(f"未注册的规则: {kind}，可用: {list(RULES)}")
        rules.append(cls(c))
    return rules
