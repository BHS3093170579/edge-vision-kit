"""压测：对同一个视频源跑 N 帧，输出均摊延迟与 FPS。

    python scripts/bench.py --source assets/demo.mp4 --weights yolo11n.pt --frames 120
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core import ModelPool, Pipeline, build_rules  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="视频文件或 RTSP")
    ap.add_argument("--weights", default="yolo11n.pt")
    ap.add_argument("--frames", type=int, default=120)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--track", action="store_true", default=True)
    args = ap.parse_args()

    pool = ModelPool()
    rules = build_rules([{"name": "count", "labels": ["person"], "max_count": 1000}])
    pipe = Pipeline(
        camera_id="bench",
        source=args.source,
        weights=args.weights,
        rules=rules,
        pool=pool,
        conf=args.conf,
        imgsz=args.imgsz,
        track=args.track,
        sample_fps=0,
    )

    lat: list[float] = []
    t0 = time.perf_counter()
    n = 0
    for result, _ in pipe.run(max_frames=args.frames):
        lat.append(result.latency_ms)
        n += 1
    total = time.perf_counter() - t0

    if not lat:
        print("没有取到帧，检查源")
        return

    print(f"帧数      {n}")
    print(f"总耗时    {total:.2f} s")
    print(f"均摊      {total / n * 1000:.1f} ms/帧  ({n / total:.1f} FPS)")
    print(f"推理中位  {statistics.median(lat):.1f} ms  p95 {sorted(lat)[int(len(lat) * 0.95) - 1]:.1f} ms")
    print(f"模型加载  {pool.stats()}")


if __name__ == "__main__":
    main()
