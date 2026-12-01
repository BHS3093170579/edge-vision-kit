"""事件分发：异步落盘 + 可选 webhook 推送。

设计原则：推理线程绝不因写盘或网络阻塞。队列满了丢最旧的，宁可少记一条也不卡画面。
"""

from __future__ import annotations

import json
import threading
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from queue import Empty, Full, Queue
from typing import Callable


@dataclass
class Event:
    event_id: str
    camera_id: str
    rule: str
    state: str
    message: str
    track_id: int = 0
    timestamp: float = 0.0
    snapshot: str | None = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["time"] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.timestamp or time.time()))
        return d


class Dispatcher:
    """把事件丢进队列，后台线程负责落盘与推送。

    Args:
        jsonl_path: 落盘路径，None 表示不落盘。
        webhook_url: 推送地址（钉钉/企业微信/自建 HTTP 均可），空表示不推。
        maxsize: 队列长度。
        on_event: 额外的回调，用于 UI 里直接拿事件。
    """

    def __init__(
        self,
        jsonl_path: str | Path | None = None,
        webhook_url: str = "",
        maxsize: int = 200,
        on_event: Callable[[Event], None] | None = None,
        timeout: float = 3.0,
    ) -> None:
        self.jsonl_path = Path(jsonl_path) if jsonl_path else None
        if self.jsonl_path:
            self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        self.webhook_url = webhook_url
        self.timeout = timeout
        self.on_event = on_event
        self._q: Queue[Event] = Queue(maxsize=maxsize)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.stats = {"pushed": 0, "sent": 0, "failed": 0, "dropped": 0}

    # ---------------------------------------------------------------- 生命周期
    def start(self) -> "Dispatcher":
        if self._thread and self._thread.is_alive():
            return self
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="dispatcher", daemon=True)
        self._thread.start()
        return self

    def stop(self, timeout: float = 3.0) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=timeout)

    # ---------------------------------------------------------------- 投递
    def push(self, event: Event) -> bool:
        self.stats["pushed"] += 1
        try:
            self._q.put_nowait(event)
        except Full:
            self.stats["dropped"] += 1
            return False
        if self.on_event:
            self.on_event(event)
        return True

    def push_result(self, camera_id: str, rule: str, state: str, message: str, track_id: int = 0, snapshot: str | None = None) -> Event:
        ev = Event(
            event_id=f"{camera_id}-{int(time.time() * 1000)}-{rule}",
            camera_id=camera_id,
            rule=rule,
            state=state,
            message=message,
            track_id=track_id,
            timestamp=time.time(),
            snapshot=snapshot,
        )
        self.push(ev)
        return ev

    # ---------------------------------------------------------------- 后台
    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                ev = self._q.get(timeout=0.3)
            except Empty:
                continue
            try:
                self._write(ev)
                if self.webhook_url:
                    self._post(ev)
                self.stats["sent"] += 1
            except Exception:
                self.stats["failed"] += 1

    def _write(self, ev: Event) -> None:
        if not self.jsonl_path:
            return
        with self.jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(ev.to_dict(), ensure_ascii=False) + "\n")

    def _post(self, ev: Event) -> None:
        body = json.dumps(
            {"msgtype": "text", "text": {"content": f"[{ev.rule}] {ev.camera_id}\n{ev.message}"}},
            ensure_ascii=False,
        ).encode("utf-8")
        req = urllib.request.Request(
            self.webhook_url,
            data=body,
            headers={"Content-Type": "application/json; charset=utf-8"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            resp.read(1)
