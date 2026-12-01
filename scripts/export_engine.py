"""把 .pt 导出成 ONNX 或 TensorRT engine。

    python scripts/export_engine.py yolo11n.pt --format engine --imgsz 640 --half
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description="导出 ONNX / TensorRT engine")
    ap.add_argument("weights", help=".pt 权重路径")
    ap.add_argument("--format", default="engine", choices=["onnx", "engine"], help="导出格式")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--half", action="store_true", help="engine 用 FP16")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.weights)
    kwargs = dict(format=args.format, imgsz=args.imgsz, batch=args.batch, device=args.device)
    if args.format == "engine":
        kwargs["half"] = args.half
    if args.format == "onnx":
        kwargs["opset"] = 18

    path = model.export(**kwargs)
    p = Path(str(path))
    print(f"导出完成: {p}  ({p.stat().st_size / 1024 / 1024:.1f} MB)")


if __name__ == "__main__":
    main()
