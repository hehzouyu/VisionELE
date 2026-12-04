# VisionELE · 绝缘卫士

武汉理工大学电气工程创新创业实践／大创项目工作区，包含绝缘子缺陷检测和电力巡检复检仿真系统。

## 当前研究状态

**NO-GO，当前方法主线已收尾。** B4 未达到冻结的第五阶段验收条件。配对仿真、开发归因、代码和台账均保留，用于复现和技术报告。正式校准、真实缺陷视频跨帧验证、独立新鲜最终测试与真机闭环证据仍缺失。默认确认方式和调度方式为 `legacy_k_confirm` 与 `fifo`。

[项目研究状态](Demos/insulator_guardian/PROJECT_RESEARCH_STATUS.md) · [第五阶段负结果](Demos/insulator_guardian/STAGE5_NEGATIVE_RESULTS.md) · [可复用资产与复现](Demos/insulator_guardian/REUSABLE_ASSETS.md) · [研究证据矩阵](Demos/insulator_guardian/RESEARCH_EVIDENCE_MATRIX.md) · [NO-GO 收尾与恢复条件](Demos/insulator_guardian/NO_GO_CLOSURE.md)

**冻结状态：`FROZEN_NO_GO`** — 当前研究状态已冻结为只读本地快照，详见 [FROZEN_STATE.md](Demos/insulator_guardian/FROZEN_STATE.md)。

## 目录

| 路径 | 内容 |
| --- | --- |
| `Demos/insulator_guardian/` | 主体代码：`src/{vision,decision,integration,enhanced,utils}`、`configs/`、`scripts/`、`tests/` |
| `Demos/results/` | 评测 JSON/Markdown、轨迹图、延迟图、增强模块报告（权重与训练图像不入库） |
| `Demos/WORKLOG.md` | 全部实验矩阵、踩坑记录、后续待办 |
| `report2Stu/` | 课程报告（LaTeX 源 + 7 页 PDF，含附录 A「创新点与论证缺口」）与创新点问题清单 |
| `.dsh/skills/` | 课程报告 / 文献 / 格式三个项目级 skill |
| `绝缘卫士_*.md` | 技术路线、实现方案、项目方案、技术实现构想 |

## 快速开始

```bash
cd Demos/insulator_guardian

# 决策闭环 demo（仿真检测器 + A* + DWA + 复检调度）
python scripts/demo_pipeline.py --max-steps 3000

# 视觉线：数据准备 → 训练 → 评测（需要 torch + ultralytics，见 requirements.txt）
python scripts/prepare_dataset.py --src ../训练样本/FBID/raw --dst ../训练样本/FBID/yolo
python scripts/train_vision.py --run-name baseline_v8n --no-ca --epochs 60 --batch 96 --cache ram
python scripts/evaluate_vision.py --weights ../results/runs/baseline_v8n/weights/best.pt --split test --device 0

# 测试
python -m pytest tests -p no:cacheprovider
```

## 早期视觉实验记录

- 历史 FBID 划分（1600 张）上记录的 YOLOv8n test mAP@0.5 为 **0.906–0.917**，broken 单类 0.90–0.95。后续审计发现跨划分候选增广变体，历史结果不具备新鲜独立测试的证据等级。[数据审计](Demos/insulator_guardian/CONFIDENCE_CALIBRATION.md#数据审计)
- **CA 坐标注意力在本数据/本规模下测不出稳定增益**（差值 ≤0.12 pt，小于 seed 噪声 0.48 pt）。CA 只能写成「结构上的可选增强」，不能写成「精度提升点」。
- batch 与 seed 的交互大于 CA 的影响，**跨 batch 的数字不可互比**；本仓库所有对照均为同 batch 同 seed 数。
- 增强四模块（频域 / 图 / 小样本 / cDCGAN）只做了模块级实验，未接主干，其中频域融合为负增益（−1.80 pt）。

## 未入库内容

训练数据、`.venv`、模型权重、课程素材、原始视频、大型检测缓存和压缩事件日志继续留在 Git 之外。现有正式与开发结果保留在本地档案，完整性由 SHA-256 清单核对。[本地档案索引](Demos/insulator_guardian/NO_GO_CLOSURE.md#只读档案索引)

数据来源：[FBID](https://github.com/xxlree/FBID)（EPL-2.0）。
