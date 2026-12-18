# 稿件数值一致性核查

**结果：通过归档对账、图表再生成和正文核对。** 数值核查使用已经保存的运行、配对统计、事件归因和开发数据。所有置信区间和检验结果沿用冻结统计文件。

| 检查项 | 核验内容与结果 | 来源 |
| --- | --- | --- |
| 正式运行分母 | 主场景 360、压力场景 1,320、B0—B4 合计 1,680；A1—A3 1,008；合计 2,688。2,688 个唯一场景×种子×方案键均成功，缺失、重复、额外组合及失败均为 0 | `protocol.json`、`runs.csv`、`analysis.json` |
| 种子与正式配对 | 24 个评估种子为 3101—3124；每个场景×种子公开输入哈希唯一；两轮 SBR 的种子均为 71、83 | `protocol.json`、正式与开发运行 CSV |
| A4 和开发计数 | A4 `blocked_data_gap`。单步开发 3 场景×2 种子×7 组=42 条；有限时域开发 4 场景×2 种子×12 组=96 条，包含第二轮的单步对照。第六阶段期限开发记录也在正式运行之外 | `protocol.json`、两轮开发 CSV、`development_findings.json` |
| 正式均值 | 从运行表复算 14 场景×8 方案×4 指标共 448 个均值，与 `summary.csv` 一致。正文表 1 的 20 个展示单元格及图 1 两项指标按同源数据生成或核对。B4 主三档 89/216=41.20% | `runs.csv`、`summary.csv`、归因 CSV |
| 正式区间与检验 | 24 项主比较各有 24 对，共核查 576 条逐种子差。表 2、图 2 均使用归档 24 个区间。Holm 最小校正 p=0.1800。高误差 B4−B1 为 0.00 pp，95% CI [−12.50, +12.50] pp，冻结界值 −10 pp。中误差 B4−B3 真实差为 0.00 pp，95% CI [−5.56, +5.56] pp，幽灵完成差 −0.1667，95% CI [−0.3750, 0.0000] 次／运行 | `paired_seed_differences.csv`、`paired_comparisons.csv`、`analysis.json` |
| 压力场景与消融 | 相关误检 B4 幽灵完成 0.0417；对 B1/B2 的未校正 p 为 0.1120/0.1247。A1/A2/A3 主三档真实完成率为 43.98%/31.94%/40.28%。A3 实走路径均值差约 +0.33 m，高误差 +0.814 m | `summary.csv`、`paired_comparisons.csv`、`ablations.csv`、`failure_case.json`、归因报告 |
| 时限与图 3 | 正式 2,688 次均为 30.0 s 和 `mission_step_limit`。B4 的 216 个真值机会分为 89 匹配完成、66 路径预算、29 非正效用、23 单任务导航期限、其余 9；B3/B4 幽灵漏斗 54/54、32/10、21/10 | `runs.csv`、`loss_breakdown.csv`、`task_lifecycle_attribution.csv` |
| 收益与定位归因 | 确认收益 291 条，范围 0.5010–0.6150，中位数 0.5549；支持项 123/123 为 1。45 次多任务决策中最近目标与最小新增路径各重合 43 次，最大收益重合 26 次；25/26 个大偏差场景原口径幽灵完成为单一真实来源且定位超差（0.735–0.916 m） | `utility_track_scores.csv`、`utility_mechanism_analysis.csv`、`localization_truth_coupling.csv` |
| 图 4 | 分两轮显示全部 21 与 48 个场景×方案均值。每格 2 个开发种子；完成率色阶固定为 0%—100%。两轮均无误差线或置信区间 | `dev_runs.csv`、`horizon_dev_runs.csv`、`figure_data.json` |
| 正文引用 | 正文编号、参考文献表和审计 CSV 中 9 条已核验记录完全对应。另 1 条待办没有正文编号；所有稿件中的本地图表和证据链接均可解析 | [参考文献审计](reference_audit.csv) |
| 只读档案保护 | 逐文件重核 6,090 个正式档案（文件清单、字节数、SHA-256），257 个归因档案和 15 个 SBR 封存条目，均与已有清单一致 | `baseline_manifest.json`、`archive_snapshot_before.json`、`sbr_closure_manifest.json` |
| 再生成 | 重跑生成器后 13 个派生文件逐字节一致，含表、计数、图数据、图 1—4 的 PNG 和 PDF。用内存副本验证缺行、重复行和失败记录都会中止对账 | `build_paper_package.py` |

百分比为真值机会的任务完成率，百分点为该比例之差，幽灵完成的差值以次／运行表示。主三档等权均值用于描述，正式推断单位为场景内种子。图 2 区间为逐比较 95% Bootstrap 区间，显著性判断来自对应 Holm 校正结果。

[计数核验报告](../../results/paper_evidence_package/RUN_COUNT_VERIFICATION.md) · [正式结果表](../../results/paper_evidence_package/FORMAL_RESULTS_TABLES.md) · [图表数据](../../results/paper_evidence_package/figure_data.json)
