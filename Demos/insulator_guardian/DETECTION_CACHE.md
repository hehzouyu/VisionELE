# 检测缓存与回放

缓存保存每个输入帧的一次检测结果。离线分析和闭环回放复用同一份 JSON。建议把生成文件写入 `../results/detection_cache/`，文件名使用 `*.detections.json`。生成器拒绝覆盖已有缓存。小型仿真格式样例在 `tests/fixtures/detection_cache_v1.json`。

## 生成

在 `Demos/insulator_guardian` 下运行。图片模式依赖项目已有的 Torch 和 Ultralytics。视频模式另需 PyAV（`av`）。

```powershell
python scripts/cache_detections.py --source real_image --dataset FBID --input ../训练样本/FBID/yolo/images/test --media-root ../训练样本/FBID/yolo --weights ../results/runs/real_degmix_b64_s1/weights/best.pt --output ../results/detection_cache/fbid_test.detections.json

python scripts/cache_detections.py --source real_video --dataset inspection_clips --input path/to/clip.webm --fps 3 --weights ../results/runs/real_degmix_b64_s1/weights/best.pt --output ../results/detection_cache/clip.detections.json
```

默认使用 CPU、640 像素推理尺寸、0.05 置信度下限、0.45 NMS IoU、每帧最多 100 框。视频抽样目标频率可设为 2–5 FPS。按视频流 0 的呈现时间采样，每个采到的原始帧只调用检测器一次。遇到缺失或倒退的呈现时间会报错。

## JSON v1

| 字段 | 含义 |
| --- | --- |
| `schema_version` | 当前为 1 |
| `source` | `real_image`、`real_video` 或 `simulation` |
| `dataset` | 由调用者指定的数据集或场景命名空间 |
| `weights` | 实际权重标识与 SHA-256。纯合成观测可为 null |
| `code_version` / `inference` | Git 版本及有效推理参数。生成器还记录关键源文件哈希和依赖版本 |
| `frames[].media_id` / `media_sha256` | 数据集内相对路径或稳定的仿真流标识。真实文件生成时记录内容哈希 |
| `frames[].event.event_id` / `frame_id` | 观测 ID 为来源、数据集、媒体 ID 和原始帧号的哈希。独立图片帧号为 0，视频帧号为解码顺序从 0 起算 |
| `timestamp` / `timestamp_s` | 已知采集时间字符串或媒体呈现时间（秒）。独立图片通常为空 |
| `pose` / `observation_station` | 实际观测所用的地图坐标 `[x_m, y_m, yaw_rad]` 或已知机位标识。缺失时为空 |
| `event.detections[]` | `bbox` 为像素 xyxy，`class_id` 沿用项目映射，`confidence` 为模型原始输出分数。支持可选的 `class_scores`、`logits` 和已有定位／跟踪字段 |

同一数据集分批生成时请固定 `--media-root`。观测 ID 跨推理配置稳定，缓存之间通过权重哈希和推理参数区分。每张图片和每个采样视频帧均保留记录，包括检测列表为空的帧。当前 Ultralytics 检测接口提供选定类别的 NMS 后分数，生成器将逐类分数和 logits 留空。标签、真值和划分清单由评价侧单独管理。

## 回放

```python
from src.integration.detection_cache import CacheReplay, DetectionCache

cache = DetectionCache.load("clip.detections.json")
replay = CacheReplay(cache, "clip.webm")
# InspectionPipeline.build(..., replay=replay, ledger_path=None)
# pipeline.process(Frame(frame_id=record.event.frame_id))
```

用缓存的原始帧号调用 `process`，抽帧跳号按缓存记录遍历。缺少媒体或帧会报错，显式空帧正常进入调度。回放读取副本，定位和跟踪产生的修改仅作用于本次读取。若没有记录观测位姿，回放仅可使用缓存已有的定位字段，闭环会跳过地面投影与基于视锥的负观测。具有观测位姿时，地面投影依然取决于相机标定和地面落点假设。

缓存回放记录的是固定观测流。改变导航策略造成的视点变化需要由仿真事件源按各自轨迹产生，不能把另一条轨迹拍到的帧解释为当前机器人拍摄的帧。
