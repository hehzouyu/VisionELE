# VisionELE · 绝缘卫士

武汉理工大学电气工程创新创业实践／大创项目。工程面向绝缘子缺陷检测和电力巡检复检，集成检测缓存、多帧目标生命周期、复检任务调度、A* 全局规划、DWA 局部运动及逐事件评价。

**研究状态：`FROZEN_NO_GO`。** 正式仿真与后续开发诊断均已收尾。当前论文研究固定观测流下的调度—运动反馈、配对评价和失效归因。

## 论文与研究材料

**《固定观测流下电力巡检机器人复检调度的配对评价与失效归因》**

论文为中文匿名投稿稿，使用 XeLaTeX 和 `ctexart` 编排，共 9 页，包含 4 张图、6 张表及 11 条参考文献。

- [论文 PDF（可下载）](Demos/insulator_guardian/paper/submission/固定观测流下电力巡检复检调度论文_投稿版.pdf)
- [LaTeX 源码](Demos/insulator_guardian/paper/submission/固定观测流下电力巡检复检调度论文_投稿版.tex) · [编译所需图件](Demos/insulator_guardian/paper/submission/figures)
- [审查版 Markdown](Demos/insulator_guardian/paper/manuscript_cn_v3_reviewed.md) · [最终审查报告](Demos/insulator_guardian/paper/final_review_v3.md)
- [正式结果汇总](Demos/results/paper_evidence_package/FORMAL_RESULTS_TABLES.md) · [主张与证据](Demos/insulator_guardian/paper/claim_evidence_v3.md) · [数值核验](Demos/insulator_guardian/paper/numerical_recheck_v3.md)

## 研究结论

冻结正式协议覆盖 14 个场景、24 个评估种子。B0—B4 方法比较共 1,680 次，A1—A3 消融共 1,008 次，合计 **2,688 次正式运行**。A4 校准消融因独立数据缺口处于 `blocked_data_gap`。

![三个主场景下各方法的复检完成率与幽灵完成数](Demos/insulator_guardian/paper/submission/figures/fig1_formal_b0_b4_main.png)

三个主场景的等权描述性均值（每方法 72 次运行）：

| 方法 | 确认与调度 | 真实复检完成率 | 幽灵完成（次／运行） |
| --- | --- | ---: | ---: |
| B0 | 固定路线巡检 | 0.00% | 0.000 |
| B1 | 单帧确认＋最近可行机位 | 34.72% | 0.375 |
| B2 | 旧空间计数确认＋最近可行机位 | 37.04% | 0.222 |
| B3 | 目标生命周期＋最近可行机位 | 39.81% | 0.292 |
| B4 | 目标生命周期＋启发式效用派工 | 41.20% | 0.139 |

- **B4 未通过冻结验收。** 24 项主比较经 Holm 校正均未达到预设显著性标准，高误差场景也未建立 B4 相对 B1 的真实复检完成率非劣效。
- B3 和 B4 在主场景中各创建 54 个幽灵任务，分别启动 32、10 个，完成 21、10 个。差异主要发生于派工入口，感知改善尚无证据支持。
- B4 的 216 个真值机会包含 89 个首次匹配完成。三类主要损失为路径预算拒绝 66 个、非正效用跳过 29 个及导航期限 23 个。
- 全部正式运行均于 30 s 上限结束。路径仅描述该窗口内的实际运动。任务完成由到达与停留触发，到达后的视觉采证和目标身份核验需要独立证据。
- 开发性反事实诊断覆盖 38 个事件、46 次分支，净任务完成数增加／持平／减少分别为 2／38／6。完成上界分析覆盖 336 对归档运行，245 个非空精确求解配对均未收紧逐任务上限，最终保留论文 v3。两项分析均处于正式运行之外。

[第五阶段负结果](Demos/insulator_guardian/STAGE5_NEGATIVE_RESULTS.md) · [反事实诊断 v2](Demos/results/counterfactual_dev/v2/summary.md) · [归档完成界限分析](Demos/results/archived_completion_bounds_v1/conclusion.md) · [研究收尾](Demos/insulator_guardian/NO_GO_CLOSURE.md)

研究结论限于冻结的固定合成观测流。正式温度校准器、无泄漏独立最终测试、真实视频身份验证和真机闭环证据仍缺失。

## 项目结构

| 模块 | 入口与说明 |
| --- | --- |
| `src/vision/` | 检测与数据处理，[置信度校准与数据审计](Demos/insulator_guardian/CONFIDENCE_CALIBRATION.md) |
| `src/decision/` | [目标生命周期](Demos/insulator_guardian/TARGET_LIFECYCLE.md)、[复检调度与导航](Demos/insulator_guardian/REVISIT_DISPATCH.md) |
| `src/integration/` | [检测缓存](Demos/insulator_guardian/DETECTION_CACHE.md)、仿真交互及[配对评价](Demos/insulator_guardian/PAIRED_DISPATCH.md) |
| [configs/](Demos/insulator_guardian/configs) | 工程配置与实验协议。默认使用 `legacy_k_confirm` 和 `fifo` |
| [scripts/](Demos/insulator_guardian/scripts) · [tests/](Demos/insulator_guardian/tests) | 运行、分析与测试入口 |
| [paper/](Demos/insulator_guardian/paper) | 论文、投稿稿和审计记录 |
| [Demos/results/](Demos/results) | 公开结果摘要、衍生分析表、图件及冻结清单 |
| [Demos/WORKLOG.md](Demos/WORKLOG.md) · [report2Stu/](report2Stu) | 工程历史与课程报告 |

## 复现与运行

### 1. 工程测试和独立演示

以下命令以 Windows PowerShell 为例，建议使用 Python 3.12。基础依赖见 [requirements.txt](Demos/insulator_guardian/requirements.txt)，真实视觉推理需另行准备数据、模型及可选视觉依赖。

```powershell
git clone https://github.com/hehzouyu/VisionELE.git
cd VisionELE
python -m venv .venv
./.venv/Scripts/python.exe -m pip install -r Demos/insulator_guardian/requirements.txt
cd Demos/insulator_guardian
../../.venv/Scripts/python.exe -m pytest tests -p no:cacheprovider -rs
```

可单独运行 A*、DWA 和任务调度仿真演示，输出写入独立临时目录。

```powershell
../../.venv/Scripts/python.exe scripts/demo_pipeline.py --max-steps 800 --seed 7 --out-dir ../../.tmp_readme_demo
```

### 2. 编译论文

从仓库根目录进入投稿稿目录。已安装 XeLaTeX 与 latexmk 的环境可直接运行。

```powershell
cd Demos/insulator_guardian/paper/submission
latexmk -xelatex -interaction=nonstopmode -halt-on-error "固定观测流下电力巡检复检调度论文_投稿版.tex"
```

### 3. 正式研究证据与复现范围

| 材料 | 入口 |
| --- | --- |
| 实验方法与配置 | [配对评价说明](Demos/insulator_guardian/PAIRED_DISPATCH.md) · [配对配置](Demos/insulator_guardian/configs/paired_dispatch.yaml) |
| 论文图表与计数 | [论文证据包](Demos/results/paper_evidence_package) · [正式运行计数核验](Demos/results/paper_evidence_package/RUN_COUNT_VERIFICATION.md) |
| 冻结记录及依赖 | [冻结状态](Demos/insulator_guardian/FROZEN_STATE.md) · [环境记录](Demos/results/research_freeze_20261204_203416/ENVIRONMENT.txt) · [SHA-256 文件清单](Demos/results/research_freeze_20261204_203416/FILE_INVENTORY.csv) |
| 归档核验命令 | [可复用资产与复现入口](Demos/insulator_guardian/REUSABLE_ASSETS.md) · [归档复现指南](Demos/results/paper_evidence_package/REPRODUCTION_GUIDE.md) |
| 研究版本标签 | [冻结 NO-GO](https://github.com/hehzouyu/VisionELE/tree/visionele-no-go-frozen) · [SBR 探索收尾](https://github.com/hehzouyu/VisionELE/tree/visionele-sbr-no-go) |

完整正式运行、逐事件压缩日志、训练图像、视频、检测大型缓存、权重及部分数据审计档案依照 Git 忽略规则保存在本地。归档复现指南的只读核验命令需要对应文件。GitHub 已提供源码、论文及上述证据摘要，完整正式实验档案目前尚未公开。历史指南保留冻结时的标签状态和原始路径记录，两枚研究标签现已上传到远端。

## 早期视觉实验记录

- 历史 FBID 划分（1,600 张）上记录的 YOLOv8n test mAP@0.5 为 0.906–0.917，broken 单类为 0.90–0.95。后续审计发现跨划分候选增广变体，历史结果的独立测试证据不足。[数据审计](Demos/insulator_guardian/CONFIDENCE_CALIBRATION.md)
- CA 坐标注意力在该数据与规模下未表现出稳定增益，差值不超过 0.12 个百分点，种子波动为 0.48 个百分点。batch 与 seed 的交互也会影响比较结果。
- 频域、图学习、小样本及 cDCGAN 模块保留模块级实现和实验记录。其中频域融合记录为 −1.80 个百分点。

历史数据来源为 [FBID](https://github.com/xxlree/FBID)（EPL-2.0）。
