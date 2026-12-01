"""取流：文件、RTSP、USB 摄像头统一成「逐帧产出」。

只做三件事：打开、按采样率跳帧、断流重连。推理不在这里。
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Iterator

import cv2
import numpy as np


@dataclass
class Frame:
    """一帧图像 + 它的时间戳（秒）。"""

    index: int
    timestamp: float
    image: np.ndarray


class VideoSource:
    """统一视频源。

    Args:
        source: 文件路径 / RTSP 地址 / 摄像头序号。
        sample_fps: 抽帧率，0 表示不抽帧。
        loop: 文件播完后是否循环（RTSP 无所谓）。
        reconnect: RTSP 断流后是否重连。
    """

    def __init__(
        self,
        source: str | int,
        sample_fps: float = 0.0,
        loop: bool = False,
        reconnect: bool = True,
        rec_width: int | None = None,
        rec_height: int | None = None,
    ) -> None:
        self.source = source
        self.sample_fps = float(sample_fps or 0)
        self.loop = loop
        self.reconnect = reconnect
        self.rec_width = rec_width
        self.rec_height = rec_height

        self._cap: cv2.VideoCapture | None = None
        self._src_fps = 0.0
        self._step = 1
        self._index = 0
        self._t0 = time.time()

        self.is_stream = isinstance(source, str) and source.lower().startswith(("rtsp://", "rtmp://", "http://"))

    # ---------------------------------------------------------------- 打开
    def open(self) -> bool:
        cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG) if self.is_stream else cv2.VideoCapture(self.source)
        if self.is_stream:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not cap.isOpened():
            return False

        if self.rec_width:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.rec_width)
        if self.rec_height:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.rec_height)

        self._cap = cap
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        self._src_fps = fps if 5 <= fps <= 120 else 25.0
        self._step = max(1, int(round(self._src_fps / self.sample_fps))) if self.sample_fps > 0 else 1
        self._index = 0
        self._t0 = time.time()
        return True

    # ---------------------------------------------------------------- 读帧
    def frames(self) -> Iterator[Frame]:
        """逐帧产出，直到流结束（或文件播完且不循环）。"""
        if self._cap is None and not self.open():
            return

        assert self._cap is not None
        miss = 0
        while True:
            ok, img = self._cap.read()
            if not ok or img is None:
                if self.is_stream and self.reconnect and miss < 3:
                    miss += 1
                    time.sleep(0.5)
                    self._cap.release()
                    if self.open():
                        continue
                if self.loop and not self.is_stream:
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                break
            miss = 0

            if self._step > 1:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, self._cap.get(cv2.CAP_PROP_POS_FRAMES) + self._step - 1)

            # 文件按帧号推时间，直播按墙钟
            if self.is_stream:
                ts = time.time() - self._t0
            else:
                ts = self._index * (self._step / self._src_fps)

            yield Frame(index=self._index, timestamp=ts, image=img)
            self._index += 1

    # ---------------------------------------------------------------- 关闭
    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> "VideoSource":
        self.open()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @property
    def info(self) -> dict[str, float | int]:
        return {"src_fps": self._src_fps, "step": self._step, "is_stream": int(self.is_stream)}
