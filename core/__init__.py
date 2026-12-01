"""轻量边缘视觉推理框架。

只做四件事：取流、推理、规则判定、事件分发。
业务规则以插件方式接入，框架本身不预设场景。

典型用法::

    from core import Pipeline, ModelPool, build_rules

    pool = ModelPool()
    rules = build_rules([{"name": "count", "labels": ["person"], "max_count": 5}])
    pipe = Pipeline("cam01", "assets/demo.mp4", "yolo11n.pt", rules=rules, pool=pool)
    for result, vis in pipe.run(max_frames=100):
        print(result.camera_id, result.index, len(result.tracks))
"""

from .dispatcher import Dispatcher, Event
from .model_pool import ModelPool
from .pipeline import Pipeline
from .rules import RULES, CountRule, RegionRule, Rule, build_rules, point_in_polygon
from .stream import Frame, VideoSource
from .types import Detection, FrameResult, RuleResult, Track

__all__ = [
    "Dispatcher",
    "Event",
    "ModelPool",
    "Pipeline",
    "RULES",
    "Rule",
    "RegionRule",
    "CountRule",
    "build_rules",
    "point_in_polygon",
    "Frame",
    "VideoSource",
    "Detection",
    "Track",
    "RuleResult",
    "FrameResult",
]

__version__ = "0.1.0"
