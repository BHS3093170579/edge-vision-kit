# 架构说明

## 分层

```
取流层  core/stream.py
   VideoSource：文件 / RTSP / 摄像头统一成「逐帧产出」
   只负责打开、按 sample_fps 跳帧、断流重连；不碰推理

推理层  core/model_pool.py
   ModelPool：按权重路径缓存模型实例，多路共享
   predict()：一次调用返回 list[Detection]，可选开启 ByteTrack 让框带上 track_id

规则层  core/rules.py
   Rule：基类，实现 update() 即可
   内置两条示例：RegionRule（区域停留）、CountRule（数量阈值）
   RULES 注册表 + build_rules()：配置里的名字直接映射到类

编排层  core/pipeline.py
   Pipeline：一路相机一条链，读帧 → 推理 → 拼轨迹 → 跑规则 → 抓拍 → 画图

分发层  core/dispatcher.py
   Dispatcher：有界队列 + 后台线程，JSONL 落盘与 webhook 推送都在后台
   队列满时丢最旧，保证推理线程不被阻塞
```

## 一帧的数据流

1. `VideoSource.frames()` 产出 `Frame(index, timestamp, image)`
2. `Pipeline.process()` 调 `ModelPool.predict()` 得到 `Detection` 列表
3. `_update_tracks()` 按 `track_id` 维护 `Track`，5 秒未出现的轨迹被清理
4. 每条规则拿 `list[Track]` 判一遍，产出 `RuleResult`
5. `abnormal` 的结果抓拍存盘，其余忽略
6. `Dispatcher.push_result()` 入队，后台线程写 JSONL / POST webhook

## 关键取舍

**为什么规则只吃 Track 不吃原始框**：规则逻辑几乎都依赖「同一个人」的连续性，
把 track_id 在框架层统一了，规则里就不用各自维护跟踪。

**为什么队列满要丢数据**：边缘设备上写盘和网络都会抖动，如果反压到推理线程，
画面会一顿一顿。宁可少记一条事件，也不要卡帧。

**为什么模型按路径缓存**：同一权重被多路引用时只加载一次；不同权重（比如检测 + 姿态）
各占一个实例，显存可控。

**为什么没做多进程**：单进程内多个 Pipeline 共享 ModelPool，已经能吃满一张卡；
多进程会让每个进程各自开 CUDA 上下文，显存反而浪费。

## 扩展点

- 新规则：继承 `Rule`，注册进 `RULES`，配置里写名字
- 新数据源：改 `VideoSource`，或在 `Pipeline` 里替换 `frames()` 的来源
- 新分发通道：`Dispatcher.push()` 之外加分支，或替换 `_post()`
