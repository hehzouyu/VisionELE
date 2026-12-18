# 检测框置信度校准

项目收尾时，`calibration`、`internal_validation`、`final_test` 仍为 `data_gap`，未发布正式温度校准器。代码及审计数据保留供复用。[研究状态](PROJECT_RESEARCH_STATUS.md) · [恢复前置条件](NO_GO_CLOSURE.md)

## 数据审计

本地路径以下以 `Demos/训练样本` 为基准。项目类别固定为 `0 normal / 1 flashover / 2 broken`。

| 数据 | 标注、映射与本地库存 | 许可与用途 |
| --- | --- | --- |
| FBID `raw/`、`yolo/` | YOLO 归一化 xywh。原始 ID `0 pollution_flashover → 1`、`1 broken → 2`、`2 insulator → 0`。项目划分 1152／128／320 张 | 仓库标示 EPL-2.0，原始网络图像逐张权利范围 unknown。训练与历史评估跨增广家族，三项正式用途均未准入 |
| CPLID `raw/`、`yolo/`、`string/` | 原始 VOC `insulator → 0`、`defect → 2`。本地 YOLO `val` 143 张，239 个 normal 框和 47 个 broken 框。另有整串重标口径 | 当前本地副本的影像许可 unknown。与 IDD 47 张内容相同，缺场景和增广家族清单。暂未准入 |
| IDD `raw/`、`yolo/` | 此处 IDD 是本地 CPLID 缺陷子集目录名。原始 VOC 同一图片有局部 defect 与整串 insulator 的独立标注。当前 YOLO 版本为 248 张、248 个局部 broken 框 | 影像许可 unknown。不得按目录名视作与 CPLID 独立，也不得把局部框与整串框混作统一真值 |

`real_degmix_b64_s1` 的 `args.yaml` 指向 `DEG/data_s3.yaml`。训练清单含 1152 张 FBID 训练原图与其 1152 张退化版本。验证使用 128 张 FBID 验证图，历史评价使用 320 张测试原图和其 320 张退化版本。历史 WORKLOG 还记录了该系列权重在困难测试集上的置信度阈值扫描，以及 CPLID／IDD 跨域评估。以上图像均无新鲜独立测试依据。

实际 SHA-256 审计发现 CPLID 和 IDD 共享 47 张图。FBID 的数字主干筛查发现 train–val 102、train–test 200、val–test 58 个候选变体家族。两对 train–test 文件经 128×128 灰度对照，与 180° 旋转版本的平均绝对像素差分别为 0.0013、0.0094（0–255 尺度），包括阶段一 FBID smoke 图 `000000986d.jpeg`。数字主干用于筛查风险，无法证明剩余图像之间没有共同原图或场景。当前正式校准、内部验证、最终测试均有 **0 张通过审计的图像**。

## 已冻结的标签和评价规则

以每个缓存帧为单位，在项目类别空间内按原始置信度降序贪心匹配，分数相同按预测在缓存中的序号处理。只匹配同类别且 IoU ≥ 0.5 的未占用普通真值，优先较高 IoU，平局按真值 ID。每个真值最多产生一个正确框。重复预测、类别错误、位置不匹配及无效预测框计为错误。标注导入时显式把 difficult／ignore 转成 `ignore: true`，同类命中此类真值的框在没有命中普通真值或普通真值重复判定时忽略。异常真值报错，坐标以原图像素 xyxy 表示。空标注帧的预测计为 FP，空预测帧保留未匹配的普通真值。逐框输出预测 ID、真值 ID、两者类别、IoU、匹配状态和 y。

仅有 NMS 后选定类别的分数 `s`。用 `z=logit(clip(s, 1e-12, 1−1e-12))` 得到二元分数变换，输出 `sigmoid(z/T)`。该变换不恢复检测头的逐类 logits。只在校准集拟合单个正数 T，用 NLL 对逆温度的一阶导数做确定性二分。边界 T∈[0.05,20]，正负样本各至少 10 个。最优值在边界、不可识别、样本不足或不收敛均写入状态，不发布校准器。

Brier、NLL 和 ECE 衡量已产生检测框的条件正确性。漏检通过普通真值总数与通过阈值的正确框计入，不能靠 Brier 或 ECE 推断。等宽和等样本分箱各固定 10 箱，平分等样本箱时同分数保留稳定原始顺序。阈值固定为 0.05、0.10、0.25、0.50、0.75、0.90；报告 Precision、Recall、TP、FP、FN。测试结果只用于观察，调度阈值应在校准或内部验证集上冻结。

## 命令和输入

在 `Demos/insulator_guardian` 执行：

```powershell
../../.venv/python.exe scripts/audit_calibration_data.py --data-root ../训练样本 --output ../results/confidence_calibration/data_audit.json
../../.venv/python.exe scripts/calibrate_confidence.py fit --partition partition.json --annotations calibration_labels.json --run-dir ../results/confidence_calibration/frozen_run
../../.venv/python.exe scripts/calibrate_confidence.py evaluate --role validation --partition partition.json --annotations validation_labels.json --run-dir ../results/confidence_calibration/frozen_run
../../.venv/python.exe scripts/calibrate_confidence.py evaluate --role test --partition partition.json --annotations test_labels.json --run-dir ../results/confidence_calibration/frozen_run
../../.venv/python.exe scripts/calibrate_confidence.py apply --cache original.detections.json --calibrator ../results/confidence_calibration/frozen_run/calibrator.json --output derived.detections.json
```

`partition.json` 需记录 `audit_status: verified`、`grouping_evidence`、`s3_exclusion_evidence`、`excluded_groups`、`excluded_media_sha256`，以及逐角色 `annotation_hashes`、逐缓存文件 `cache_hashes`。每行 `frames` 给定 `role`、`dataset`、相对清单的 `cache`、`event_id`、`media_sha256` 和非空 `groups`。组 ID 在跨数据集比较时也需要一致，应涵盖源视频、场景、同源照片和各增广版本。标注文件按事件 ID 映射到列表，每个框包含 `truth_id`、`class_id`、`bbox` 和可选 `ignore`。空列表表示已检查无真值。每个角色使用独立的原始缓存与标注文件。

成功拟合输出 `fit.json` 和带哈希的 `calibrator.json`。每个已运行角色输出 `metrics.json`、`matches.jsonl`、`reliability.png`。最终测试需先完成同一校准器的内部验证，同一运行目录只允许启动一次测试。派生缓存保留原始置信度、框、类别、原始帧号与位置，并附加校准概率及来源字段。

目前数据审计阻止正式拟合。Dalekovod 缓存可用于后续应用兼容性检查，现有素材只有 `normal` 框且无地图坐标和跨帧缺陷标注。生命周期默认用 `raw_confidence`。有适用的冻结校准器后，可在派生缓存回放中同时设置 `scheduler.confirmation_mode: target_lifecycle` 和 `scheduler.target_lifecycle.evidence_source: calibrated_probability`；缺少概率的观测记录拒绝原因。

## 同源分组与冻结划分

```powershell
../../.venv/python.exe scripts/group_calibration_images.py --data-root ../训练样本 --weights ../results/runs/real_degmix_b64_s1/weights/best.pt --frozen-at 2026-12-04T10:51:39Z --output ../results/confidence_calibration/source_groups_frozen
```

脚本逐文件记录 FBID、CPLID、IDD 的原始、转换及注释视图，并纳入 S3 使用或历史评价的 DEG 清单。相同内容的不同路径保留为独立库存行。同源边先采用相同 SHA-256、EXIF 校正后的 96×96 RGB 像素在八种旋转／镜像方向下精确一致，以及通过原图和标签哈希核对的 DEG 生成清单。完整视图直接对齐后，平均 RGB 绝对误差不超过 0.35、99 分位误差不超过 3，且满足纹理和宽高比门限，也可作确定性近重复证据。该规则用于同源归并和保守排除，不能证明场景独立。

pHash、dHash、aHash 按汉明距离 9、10、9 检索，要求至少两项通过，对完整图和五个 80% 裁剪窗口搜索八种方向。仅哈希或数字文件名命中时保留 `needs_review`，不连入已证实分组。联系表默认生成优先复核的 120 对，索引含 CSV 的 pair ID。CSV 保留全部边与复核状态。正例变换检索用小型确定性图案测试，真实退化检索用 DEG 生成记录作分母。两类检查都不能证明实际裁剪或不同拍摄地点的全面召回。

`source_group_id` 由经证实的同源文件内容确定。核验后可以通过来源、场景或视频 ID 合并组；当前副本缺少这些可复核元数据，未知字段为空。同一组任一成员用过 S3 训练或验证，就排除整组。与排除组仅有候选边的组也保留待查，不能进入校准。FBID 原始 320 张历史测试图单独标为 `historically_evaluated`。CPLID 和 IDD 共享图片使用同一组，整串档案与局部缺陷档案均保留，不跨口径混配。

`frozen_split.json` 保存版本、固定快照时间、Git 版本、标注和权重哈希、每图与每组的归属和排除原因。固定同一 `--frozen-at` 和输入可重建同一文件。候选组按固定哈希分桶，空集合标为 `data_gap`。校准和内部验证均有合格样本时才可启动拟合；最终测试为空时，单独的内部验证仍可运行，但测试入口会在读取标注之前拒绝。任何合格划分仍需检查实际预测的类别和来源覆盖，以及正负框数。

使用此协议时，所有校准命令附加 `--frozen-split frozen_split.json`。训练分区清单增加 `frozen_split_hash`，逐帧增加 `source_path` 和 `source_group_id`，路径与冻结文件一致。校准器绑定完整划分哈希和分组版本，两者任一不一致时拒绝应用。在本批本地数据上，三个集合均为 `data_gap`，所以没有触发新的 YOLO 推理。
