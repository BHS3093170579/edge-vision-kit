"""冒烟测试：不依赖真实视频与权重下载，验证核心数据结构与规则。

    python -m tests.test_smoke
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.rules import CountRule, RegionRule, build_rules, point_in_polygon  # noqa: E402
from core.stream import Frame, VideoSource  # noqa: E402
from core.types import Detection, Track  # noqa: E402


def make_track(tid: int, cx: float = 0.5, cy: float = 0.5, label: str = "person", w: int = 1280, h: int = 720) -> Track:
    d = Detection(x1=cx * w - 20, y1=cy * h - 40, x2=cx * w + 20, y2=cy * h + 40, score=0.9, label=label, track_id=tid)
    return Track(track_id=tid, detection=d, first_ts=0.0, last_ts=0.0)


class TestGeometry(unittest.TestCase):
    def test_point_inside(self) -> None:
        poly = [(0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)]
        self.assertTrue(point_in_polygon(0.5, 0.5, poly))
        self.assertFalse(point_in_polygon(0.1, 0.1, poly))

    def test_point_outside(self) -> None:
        poly = [(0.0, 0.0), (0.1, 0.0), (0.1, 0.1)]
        self.assertFalse(point_in_polygon(0.5, 0.5, poly))


class TestRegionRule(unittest.TestCase):
    def test_accumulates_and_alerts(self) -> None:
        rule = RegionRule({"labels": ["person"], "dwell_sec": 3, "polygon": [[0.3, 0.3], [0.7, 0.3], [0.7, 0.7], [0.3, 0.7]]})
        tracks = [make_track(1)]
        states = []
        for i in range(8):
            ts = float(i)
            out = rule.update("cam", tracks, ts, (720, 1280))
            states.extend(r.state for r in out)
        self.assertIn("abnormal", states)

    def test_outside_resets(self) -> None:
        rule = RegionRule({"labels": ["person"], "dwell_sec": 2, "polygon": [[0.0, 0.0], [0.4, 0.0], [0.4, 0.4], [0.0, 0.4]]})
        inside = [make_track(1, cx=0.2, cy=0.2)]
        outside = [make_track(1, cx=0.9, cy=0.9)]
        rule.update("cam", inside, 0.0, (720, 1280))
        rule.update("cam", inside, 1.0, (720, 1280))
        rule.update("cam", outside, 2.0, (720, 1280))
        out = rule.update("cam", inside, 3.0, (720, 1280))
        self.assertFalse(any(r.state == "abnormal" for r in out))


class TestCountRule(unittest.TestCase):
    def test_threshold(self) -> None:
        rule = CountRule({"labels": ["person"], "max_count": 2, "cooldown_sec": 0})
        tracks = [make_track(i) for i in range(3)]
        out = rule.update("cam", tracks, 0.0, (720, 1280))
        self.assertTrue(any(r.is_abnormal for r in out))

    def test_below_threshold(self) -> None:
        rule = CountRule({"labels": ["person"], "max_count": 5})
        out = rule.update("cam", [make_track(1)], 0.0, (720, 1280))
        self.assertEqual(out, [])


class TestBuildRules(unittest.TestCase):
    def test_build(self) -> None:
        rules = build_rules([{"name": "count", "max_count": 3}])
        self.assertEqual(len(rules), 1)
        self.assertEqual(rules[0].name, "count")

    def test_unknown_rule_raises(self) -> None:
        with self.assertRaises(KeyError):
            build_rules([{"name": "no_such_rule"}])


class TestStream(unittest.TestCase):
    def test_bad_source(self) -> None:
        vs = VideoSource("__not_exists__.mp4")
        self.assertFalse(vs.open())
        vs.close()


class TestFrame(unittest.TestCase):
    def test_dataclass(self) -> None:
        import numpy as np

        f = Frame(index=3, timestamp=1.5, image=np.zeros((10, 10, 3), dtype=np.uint8))
        self.assertEqual(f.index, 3)
        self.assertEqual(f.image.shape, (10, 10, 3))


if __name__ == "__main__":
    unittest.main(verbosity=2)
