"""最小 Web 界面：选一个源 → 跑 → 看画面和事件。

    streamlit run web/app.py --server.port 8501
"""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core import Dispatcher, ModelPool, Pipeline, build_rules  # noqa: E402

st.set_page_config(page_title="Edge Vision Kit", layout="wide")
st.title("Edge Vision Kit")
st.caption("取流 → 推理 → 规则判定 → 事件分发　最小可运行示例")

# ---------------------------------------------------------------- 侧栏
with st.sidebar:
    st.subheader("模型")
    weights = st.text_input("权重路径", "yolo11n.pt", help="Ultralytics 支持 .pt / .onnx / .engine；不存在会自动下载官方权重")
    conf = st.slider("置信度", 0.05, 0.9, 0.25, 0.05)
    imgsz = st.select_slider("输入尺寸", [320, 480, 640, 960], 640)

    st.subheader("视频源")
    mode = st.radio("来源", ["示例视频", "上传视频", "视频路径", "RTSP"], horizontal=False)
    source: str | None = None
    if mode == "示例视频":
        demo = ROOT / "assets" / "demo.mp4"
        if demo.exists():
            source = str(demo)
            st.success(f"使用示例：{demo.name}")
        else:
            st.warning("assets/demo.mp4 不存在，请上传或填路径")
    elif mode == "上传视频":
        up = st.file_uploader("选择文件", type=["mp4", "avi", "mov", "mkv"])
        if up:
            tmp = Path(tempfile.gettempdir()) / f"evk_{int(time.time())}_{up.name}"
            tmp.write_bytes(up.getbuffer())
            source = str(tmp)
    elif mode == "视频路径":
        source = st.text_input("本地路径", "")
    else:
        source = st.text_input("RTSP 地址", "rtsp://user:pass@192.168.1.10:554/stream")

    st.subheader("规则")
    use_count = st.checkbox("数量阈值", value=True)
    max_count = st.number_input("超过这个数量报事件", 1, 200, 6)
    use_region = st.checkbox("区域停留", value=False)
    dwell = st.number_input("停留秒数", 1, 600, 8)

    st.subheader("运行")
    max_frames = st.slider("最多处理帧数（0=全部）", 0, 600, 60)
    start = st.button("开始处理", type="primary")


# ---------------------------------------------------------------- 构建规则
def build() -> list:
    cfgs: list[dict] = []
    if use_count:
        cfgs.append({"name": "count", "labels": ["person"], "max_count": int(max_count), "cooldown_sec": 15})
    if use_region:
        cfgs.append(
            {
                "name": "region",
                "labels": ["person"],
                "dwell_sec": float(dwell),
                "polygon": [[0.15, 0.25], [0.85, 0.25], [0.85, 0.95], [0.15, 0.95]],
                "cooldown_sec": 30,
            }
        )
    return build_rules(cfgs)


# ---------------------------------------------------------------- 主流程
if start:
    if not source:
        st.error("还没有可用的视频源")
        st.stop()

    events: list[dict] = []
    out_jsonl = ROOT / "outputs" / "events.jsonl"
    disp = Dispatcher(jsonl_path=out_jsonl, on_event=lambda e: events.append(e.to_dict())).start()

    pool = ModelPool()
    rules = build()
    if not rules:
        st.warning("没有启用任何规则，只做检测")

    pipe = Pipeline(
        camera_id="cam01",
        source=source,
        weights=weights,
        rules=rules,
        pool=pool,
        conf=float(conf),
        imgsz=int(imgsz),
        track=True,
        sample_fps=5.0,
        snapshot_dir=ROOT / "outputs" / "snapshots",
    )

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown("**画面**")
        image_slot = st.empty()
        metrics = st.empty()
    with right:
        st.markdown("**事件**")
        table_slot = st.empty()

    t0 = time.time()
    frames = 0
    try:
        for result, vis in pipe.run(max_frames=int(max_frames)):
            frames += 1
            if frames % 3 == 0 or frames <= 3:
                rgb = vis[:, :, ::-1]
                image_slot.image(rgb, caption=f"{result.camera_id} · 帧 {result.index} · {result.latency_ms} ms")
                if events:
                    table_slot.dataframe(events[-20:][::-1], use_container_width=True)
            elapsed = time.time() - t0

            for r in result.results:
                if r.is_abnormal:
                    disp.push_result(result.camera_id, r.rule, r.state, r.message, r.track_id, r.snapshot)

            metrics.caption(
                f"已处理 {frames} 帧　均摊 {elapsed / max(frames, 1) * 1000:.0f} ms/帧　"
                f"告警 {pipe.alert_count} 条　事件 {len(events)} 条"
            )
    except Exception as exc:
        st.error(f"处理中断：{exc}")
    finally:
        disp.stop()

    st.success(f"完成：{frames} 帧，{pipe.alert_count} 条告警。事件落盘 {out_jsonl}")
    if events:
        st.markdown("**全部事件**")
        st.dataframe(events[::-1], use_container_width=True)
else:
    st.info("左侧选好视频源和规则，点「开始处理」。")

with st.expander("目录与扩展方式"):
    st.markdown(
        """
```
core/stream.py      取流（文件 / RTSP / 摄像头，跳帧与重连）
core/model_pool.py  权重缓存与推理
core/rules.py       规则接口 + 内置两条示例规则
core/pipeline.py    单路流水线
core/dispatcher.py  事件队列、落盘、webhook
web/app.py          这个页面
```

新增规则：继承 `core.rules.Rule`，实现 `update()`，在 `RULES` 里注册名字，
配置里写 `- name: your_rule` 即可被 `build_rules` 加载。参考 `examples/custom_rule.py`。
        """
    )
