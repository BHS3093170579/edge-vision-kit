# Edge Vision Kit

轻量边缘视觉推理框架。把「取流 → 推理 → 规则判定 → 事件分发」抽成可复用的四层，
业务逻辑以规则插件的形式接入，框架本身不预设场景。

- 视频源：本地文件 / RTSP / USB 摄像头，支持跳帧与断流重连
- 推理：Ultralytics 后端，`.pt` / `.onnx` / `.engine` 均可，按权重缓存、多路共享
- 跟踪：内置 ByteTrack，检测框自带 `track_id`
- 规则：继承一个类、实现一个方法就能加，内置「区域停留」「数量阈值」两条示例
- 事件：异步队列 + JSONL 落盘 + 可选 webhook，推理线程不被写盘阻塞
- 界面：Streamlit 单页，选源、调参、看画面与事件

## 架构

```mermaid
flowchart LR
    A[VideoSource<br/>文件 / RTSP / 摄像头] --> B[Pipeline<br/>单路串行]
    B --> C[ModelPool<br/>权重缓存 + 推理]
    C --> D[Rule 列表<br/>插件式]
    D --> E[Dispatcher<br/>队列 → JSONL / webhook]
    D --> F[Web UI<br/>画面 + 事件表]
```

一帧的生命周期：读帧 → 推理得到框（带 track_id）→ 组装轨迹 → 逐条规则判定 →
abnormal 的进事件队列并抓拍 → 画框回显。

## 快速开始

```bash
pip install -r requirements.txt

# 跑一遍测试（不下载权重、不需要视频）
python -m tests.test_smoke

# 起界面
streamlit run web/app.py --server.port 8501
```

界面里选视频源、勾规则、点开始即可。默认权重 `yolo11n.pt` 不存在时会自动下载。

命令行方式：

```python
from core import Pipeline, ModelPool, build_rules, Dispatcher

pool = ModelPool()
rules = build_rules([{"name": "count", "labels": ["person"], "max_count": 6}])
disp = Dispatcher(jsonl_path="outputs/events.jsonl").start()

pipe = Pipeline("cam01", "your_video.mp4", "yolo11n.pt", rules=rules, pool=pool, track=True)
for result, vis in pipe.run(max_frames=200):
    for r in result.results:
        if r.is_abnormal:
            disp.push_result(result.camera_id, r.rule, r.state, r.message, r.track_id, r.snapshot)

disp.stop()
```

## 加一条自己的规则

```python
from core.rules import Rule
from core.types import RuleResult, Track

class MyRule(Rule):
    name = "my_rule"

    def update(self, camera_id, tracks: list[Track], ts: float, frame_shape) -> list[RuleResult]:
        if len(tracks) > 10 and self.can_alert(camera_id, 0, ts):
            return [RuleResult(rule=self.name, state="abnormal", message="人太多")]
        return []

from core.rules import RULES
RULES["my_rule"] = MyRule
```

配置里写 `- name: my_rule` 就会被 `build_rules` 加载。完整例子见 `examples/custom_rule.py`。

## 目录

```
core/
  types.py        数据结构：Detection / Track / RuleResult / FrameResult
  stream.py       取流与跳帧、重连
  model_pool.py   权重缓存与推理封装
  rules.py        规则基类、内置规则、注册表
  pipeline.py     单路流水线
  dispatcher.py   事件队列、落盘、webhook
web/app.py        Streamlit 页面
scripts/
  export_engine.py  导出 ONNX / TensorRT
  bench.py          单路压测
examples/custom_rule.py  自定义规则示例
config/example.yaml      配置样例
tests/test_smoke.py      冒烟测试
```

## 性能参考

RTX 4060 Laptop、`yolo11n`、640 输入、单路：推理约 7 ms/帧，含跳帧与画图均摊约 10 ms/帧。
TensorRT FP16 可再降到 3–4 ms。具体以 `scripts/bench.py` 实测为准。

## 已知限制

- 只做单进程；多路并行靠多个 `Pipeline` 共享 `ModelPool`，没有做进程级调度
- 规则是逐帧调用的，长时序逻辑（跨相机、跨天）需要自己维护状态
- webhook 只发文本，不做重试与去重

## License

MIT
