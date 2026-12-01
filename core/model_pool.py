"""模型池：同一权重只加载一次，多路共享。

支持 .pt / .onnx / .engine，Ultralytics 会自动选后端。
可选内置跟踪（ByteTrack），开了之后每帧的检测框带 track_id。
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from .types import Detection


class ModelPool:
    """按权重路径缓存模型实例。"""

    def __init__(self) -> None:
        self._models: dict[str, Any] = {}
        self._load_time: dict[str, float] = {}

    def get(self, weights: str | Path, task: str | None = None) -> Any:
        key = str(Path(weights).resolve()) if Path(str(weights)).exists() else str(weights)
        if key in self._models:
            return self._models[key]

        from ultralytics import YOLO

        t0 = time.time()
        model = YOLO(str(weights), task=task)
        self._models[key] = model
        self._load_time[key] = (time.time() - t0) * 1000
        return model

    @staticmethod
    def predict(
        model: Any,
        image: np.ndarray,
        conf: float = 0.25,
        iou: float = 0.5,
        imgsz: int = 640,
        classes: list[int] | None = None,
        track: bool = False,
        persist: bool = True,
    ) -> list[Detection]:
        """跑一次推理，把 Ultralytics 的结果转成框列表。"""
        if track:
            results = model.track(
                image,
                conf=conf,
                iou=iou,
                imgsz=imgsz,
                classes=classes,
                persist=persist,
                verbose=False,
            )
        else:
            results = model.predict(image, conf=conf, iou=iou, imgsz=imgsz, classes=classes, verbose=False)

        r = results[0] if results else None
        if r is None or r.boxes is None:
            return []

        names = getattr(r, "names", {}) or {}
        out: list[Detection] = []
        ids = r.boxes.id
        for i, box in enumerate(r.boxes):
            xy = box.xyxy[0].tolist()
            cls_id = int(box.cls[0])
            label = names.get(cls_id, str(cls_id))
            tid = int(ids[i]) if ids is not None else 0
            out.append(
                Detection(
                    x1=xy[0],
                    y1=xy[1],
                    x2=xy[2],
                    y2=xy[3],
                    score=float(box.conf[0]),
                    label=str(label),
                    track_id=tid,
                )
            )
        return out

    def stats(self) -> dict[str, float]:
        return {Path(k).name: round(v, 1) for k, v in self._load_time.items()}

    def clear(self) -> None:
        self._models.clear()
        self._load_time.clear()
