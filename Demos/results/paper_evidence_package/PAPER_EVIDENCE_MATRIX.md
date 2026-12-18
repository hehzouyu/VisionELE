# 论文证据矩阵（Paper Evidence Matrix）

<!-- formal-run-counts -->

B0—B4 主场景 3×24×5=360 次，压力场景 11×24×5=1,320 次，方法比较合计 1,680 次。A1—A3 的 14×24×3=1,008 次消融单列，全部正式运行合计 2,688 次。A4 为 `blocked_data_gap`。单步 SBR 与有限时域 SBR 仅使用开发种子 71、83，均在正式运行之外。

<!-- formal-run-counts -->

本矩阵严格界定 VisionELE 现有证据所能支持的论文主张、对应原始数据文件、实验类型、统计口径、证据强度以及禁止外推范围。任何摘要、正文、图表标题和结论均不得越界。

| 论文主张 | 对应数据文件 | 实验类型 | 统计口径 | 证据强度 | 禁止外推范围 |
| --- | --- | --- | --- | --- | --- |
| 1. 一次视觉推理可缓存回放并保留空帧、时间戳、输入与权重哈希 | `Demos/results/detection_cache/*.detections.json`、`tests/test_detection_cache.py` | 工程接口与回归测试 | 确定性单测与缓存结构校验 | **工程已验证** | 禁止宣称“完成真实世界闭环验证”或“Dalekovod 片段验证了缺陷复检效果” |
| 2. 目标生命周期与配对闭环仿真框架可复现且所核对的状态机与预算不变量未见违例 | `Demos/results/stage6_negative_audit/implementation_audit.json`、`tests/test_paired_dispatch.py`、`pytest-sbr-closure.txt` | 代码与日志审计 + 回归测试 | 逐事件复算、预算对账 0 错账、218 通过/1 跳过/0 失败 | **工程与审计已验证** | 禁止将基础设施正确性表述为算法有效性 |
| 3. 正式 B0—B4 方法比较中 B4 未通过冻结验收，24 项主比较经 Holm 校正均未达显著性 | `Demos/results/paired_dispatch/stage5_v1-b3d0d6d5f81d/paired_comparisons.csv`、`analysis.json` | **正式 24-seed 配对实验** | 场景内按 seed 配对、Bootstrap 95% CI、随机化翻转检验 + Holm 校正（`min p_holm = 0.18`） | **正式仿真负结果（高强度）** | 禁止宣称“B4 显著提高复检完成率或降低成本” |
| 4. 高误差档下 B4 相对 B1 未建立真实复检完成率非劣效 | `paired_comparisons.csv`、`analysis.json` | **正式 24-seed 配对实验** | `B4−B1 = 0.00 pp`，95% CI `[-12.50, +12.50] pp`，下界越过预设 `-10 pp` 非劣效界值 | **正式仿真负结果（高强度）** | 禁止宣称“B4 在高误差下保持非劣效” |
| 5. B4 相对 B3 的幽灵减少主要发生在派工入口而非识别能力提高 | `stage6_negative_audit/stage5_failure_analysis.md`、`task_lifecycle_attribution.csv` | **正式实验日志离线归因** | 主三档 B3/B4 确认与建单签名完全一致（幽灵创建 54/54，启动 32/10，完成 21/10） | **正式日志机制证据（高强度）** | 禁止宣称“幽灵减少等于识别能力提高”或“B4 能识别虚假缺陷” |
| 6. B4 收益代理在确认后收窄、帧数支持项饱和，多任务决策与最近目标高度重合 | `stage6_negative_audit/utility_mechanism_analysis.csv` | **正式实验日志离线归因** | 确认收益 0.501–0.615；123 次派工支持项全为 1；45 次多任务派工与最近/最小新增路径各重合 43 次 | **正式日志机制证据（高强度）** | 禁止宣称“当前启发式效用函数提供了稳定独立调度增益” |
| 7. B4 真实目标损失主要由路径预算拒绝、非正效用跳过和导航期限未完成导致；30 s 上限使总时间失去区分度 | `stage6_negative_audit/loss_breakdown.csv`、`target_loss_details.csv` | **正式实验日志离线归因** | 主三档 216 个真实目标：匹配完成 89、路径预算拒绝 66、非正效用跳过 29、导航期限未完成 23；全部 2,688 次触及 30 s 上限 | **正式日志机制证据（高强度）** | 禁止将截断区间内的实走路径解读为整任务更省路径 |
| 8. 大标定偏差下原口径幽灵完成主要来自真实缺陷定位超差（0.735–0.916 m > 0.72 m），须与纯背景幽灵分列 | `stage6_negative_audit/localization_truth_coupling.csv` | **正式实验日志离线归因** | B4 原口径 26 个幽灵完成中 25 个为真实来源定位超差、1 个为纯背景；保留原评价半径 0.72 m | **正式日志诊断证据（高强度）** | 禁止通过放大匹配半径重报成功，或宣称所有幽灵均为背景误检 |
| 9. 单因素延长 60 s 上限或 35 s 单任务期限均未通过双场景开发门槛 | `stage6_negative_audit/development_findings.json`、`go_no_go.md` | 第六阶段开发验证（108 次，6 种子） | 固定原预算/观测/口径的单因素开发臂对照 | **开发级负结果（中强度）** | 禁止宣称“延长时间已解决瓶颈”或用于替代正式 24-seed 验收 |
| 10. 本地数据集存在跨划分同源/近重复风险，正式温度校准与独立测试均处于 `data_gap` | `Demos/results/confidence_calibration/source_groups_frozen/frozen_split.json`、`data_audit.json` | 数据泄漏审计与来源分组 | SHA-256、96×96 旋转/镜像比对与感知哈希筛查；三角色均为 `data_gap`（0 张准入） | **数据审计确定性证据** | 禁止宣称“已完成无泄漏温度校准”或“完成新鲜独立最终测试” |
| 11. 单步 SBR 与有限时域精确 SBR（$H=3, K\le 6$）在开发场景中未解决路径挤占且对模型失配敏感，判定最终 NO-GO | `Demos/results/sequential_belief_dev/dev_summary.json`、`Demos/results/sequential_belief_horizon_dev/horizon_dev_summary.json`、`tests/test_sequential_horizon.py` | **探索性小规模开发实验**（开发种子 `71, 83`；第一轮 3 场景，第二轮 4 场景） | 描述性配对均值（不作显著性推断），配合 4 组参数失配压力测试与独立穷举一致性单测 | **探索性负结果（仅限边界说明）** | **严禁与正式方法比较或消融合并统计**；禁止宣称“SBR 经过正式 24-seed 验证”或“SBR 显著提升性能” |
| 12. 真机巡检闭环性能与现场安全性 | 无真机实测数据 | 缺失 | 无 | **无证据（缺失）** | 禁止宣称“仿真结果等于真实机器人现场有效”或“真机安全性已验证” |

## 论文严禁出现的六类宣称

1. 严禁宣称 `B4` 或 `SBR` 显著提高复检性能；
2. 严禁宣称幽灵任务减少等于识别能力提高；
3. 严禁宣称仿真结果等于真实机器人现场有效；
4. 严禁宣称真实 Dalekovod 正常片段验证了缺陷复检效果；
5. 严禁宣称已完成无泄漏温度校准；
6. 严禁宣称探索性 `SBR` 开发结果经过正式 24-seed 验证。
