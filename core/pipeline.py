"""单路流水线：取流 → 推理 → 组装轨迹 → 跑规则 → 产出结果。

一个 Pipeline 管一路相机，多路就建多个，共享同一个 ModelPool。
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np

from .model_pool import ModelPool
from .rules import Rule
from .stream import Frame, VideoSource
from .types import Detection, FrameResult, RuleResult, Track


class Pipeline:
    """一路相机的一条处理链路。

    Args:
        camera_id: 相机标识，事件里会带上。
        source: 视频源，交给 VideoSource。
        weights: 模型权重路径。
        rules: 规则实例列表。
        pool: 共享模型池。
        conf / iou / imgsz: 推理参数。
        classes: 只保留这些类别 id，None 表示全部。
        track: 是否开启内置跟踪（ByteTrack）。
        snapshot_dir: 命中 abnormal 时存图目录，None 表示不存。
    """

    def __init__(
        self,
        camera_id: str,
        source: str | int,
        weights: str | Path,
        rules: list[Rule] | None = None,
        pool: ModelPool | None = None,
        conf: float = 0.25,
        iou: float = 0.5,
        imgsz: int = 640,
        classes: list[int] | None = None,
        track: bool = True,
        sample_fps: float = 0.0,
        loop: bool = False,
        snapshot_dir: str | Path | None = None,
        draw: bool = True,
    ) -> None:
        self.camera_id = camera_id
        self.source = source
        self.weights = weights
        self.rules = rules or []
        self.pool = pool or ModelPool()
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.classes = classes
        self.track = track
        self.sample_fps = sample_fps
        self.loop = loop
        self.draw = draw

        self.snapshot_dir = Path(snapshot_dir) if snapshot_dir else None
        if self.snapshot_dir:
            self.snapshot_dir.mkdir(parents=True, exist_ok=True)

        self._tracks: dict[int, Track] = {}
        self._last_seen: dict[int, float] = {}
        self.alert_count = 0
        self.frame_count = 0

    # ---------------------------------------------------------------- 主循环
    def run(self, max_frames: int = 0) -> Iterator[tuple[FrameResult, np.ndarray]]:
        """逐帧产出 (结果, 可视化图)。max_frames=0 表示直到流结束。"""
        model = self.pool.get(self.weights)
        vs = VideoSource(self.source, sample_fps=self.sample_fps, loop=self.loop)
        if not vs.open():
            raise RuntimeError(f"打不开视频源: {self.source}")

        try:
            for frame in vs.frames():
                if max_frames and self.frame_count >= max_frames:
                    break
                result, vis = self.process(frame)
                self.frame_count += 1
                yield result, vis
        finally:
            vs.close()

    def process(self, frame: Frame) -> tuple[FrameResult, np.ndarray]:
        """处理一帧，返回结果和画好的图。"""
        t0 = time.perf_counter()
        model = self.pool.get(self.weights)
        dets = ModelPool.predict(
            model,
            frame.image,
            conf=self.conf,
            iou=self.iou,
            imgsz=self.imgsz,
            classes=self.classes,
            track=self.track,
        )
        tracks = self._update_tracks(dets, frame.timestamp)

        h, w = frame.image.shape[:2]
        results: list[RuleResult] = []
        for rule in self.rules:
            try:
                results.extend(rule.update(self.camera_id, list(tracks.values()), frame.timestamp, (h, w)))
            except Exception as exc:  # 单条规则出错不影响其它规则
                results.append(RuleResult(rule=rule.name, state="normal", message=f"规则异常: {exc}"))

        abnormal = [r for r in results if r.is_abnormal]
        self.alert_count += len(abnormal)
        for r in abnormal:
            r.snapshot = self._save_snapshot(r, frame.image)

        latency = (time.perf_counter() - t0) * 1000
        out = FrameResult(
            camera_id=self.camera_id,
            index=frame.index,
            timestamp=frame.timestamp,
            tracks=list(tracks.values()),
            results=results,
            latency_ms=round(latency, 1),
        )
        vis = self._draw(frame.image, out) if self.draw else frame.image
        return out, vis

    # ---------------------------------------------------------------- 轨迹
    def _update_tracks(self, dets: list[Detection], ts: float) -> dict[int, Track]:
        """按 track_id 维护轨迹；没开跟踪时用「上一帧最近的框」临时续号。"""
        now_seen: dict[int, Track] = {}

        if self.track:
            for d in dets:
                tid = d.track_id
                if tid <= 0:
                    continue
                t = self._tracks.get(tid)
                if t is None:
                    t = Track(track_id=tid, detection=d, first_ts=ts, last_ts=ts)
                else:
                    t.detection = d
                    t.frames_seen += 1
                    t.last_ts = ts
                now_seen[tid] = t
        else:
            for i, d in enumerate(dets, start=1):
                now_seen[i] = Track(track_id=i, detection=d, first_ts=ts, last_ts=ts)

        # 5 秒没出现的轨迹清掉，防止无限增长
        for tid in list(self._tracks):
            if ts - self._tracks[tid].last_ts > 5.0 and tid not in now_seen:
                self._tracks.pop(tid, None)

        self._tracks.update(now_seen)
        return now_seen

    # ---------------------------------------------------------------- 抓拍
    def _save_snapshot(self, result: RuleResult, image: np.ndarray) -> str | None:
        if not self.snapshot_dir:
            return None
        name = f"{self.camera_id}_{int(time.time() * 1000)}_{result.rule}.jpg"
        path = self.snapshot_dir / name
        cv2.imwrite(str(path), image)
        return str(path)

    # ---------------------------------------------------------------- 画图
    @staticmethod
    def _draw(image: np.ndarray, result: FrameResult) -> np.ndarray:
        vis = image.copy()
        for t in result.tracks:
            d = t.detection
            p1 = (int(d.x1), int(d.y1))
            p2 = (int(d.x2), int(d.y2))
            cv2.rectangle(vis, p1, p2, (0, 200, 0), 2)
            tag = f"{d.label} {d.score:.2f}"
            if d.track_id:
                tag = f"#{d.track_id} " + tag
            cv2.putText(vis, tag, (p1[0], max(12, p1[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 1, cv2.LINE_AA)

        for i, r in enumerate([x for x in result.results if x.is_abnormal]):
            cv2.putText(
                vis,
                f"[{r.rule}] {r.message}",
                (10, 24 + i * 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )
        return vis

    def reset(self) -> None:
        self._tracks.clear()
        self._last_seen.clear()
        self.alert_count = 0
        self.frame_count = 0
        for r in self.rules:
            r.reset()
