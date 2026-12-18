# 论文主张与证据审计

| 正文主张 | 对应证据 | 允许的范围 |
| --- | --- | --- |
| 缓存、生命周期、调度和 A*/DWA 可以组成可复核的任务评价链 | `detection_cache.py`、`target_lifecycle.py`、`revisit_policy.py`、配对运行记录和事件日志 | 工程能力。正式模拟使用固定合成观测流，机器人运动反馈进入下一次路径与派工 |
| 正式评价区分真值匹配完成和幽灵创建、启动、完成，可另归因真实来源定位超差 | 冻结 `protocol.json` 和 `metrics_from_journal`；`task_lifecycle_attribution.csv`、`localization_truth_coupling.csv` | 固定匹配计分与离线来源诊断分开。现场需要独立定位参考和缺陷身份标注 |
| B4 未达到冻结验收，经 Holm 校正 24 项均未达门槛，高误差相对 B1 未建立非劣效 | `analysis.json`、`paired_comparisons.csv` | 当前冻结配置和模拟场景。不能据此判断方法等效、证明普遍无效或推断现场效果 |
| B4 与 B3 的幽灵完成差主要出现于派工入口 | 主三档确认、建单签名均一致；幽灵创建 54/54、启动 32/10、完成 21/10 | 配对日志的生命周期归因。不能把更少启动解释成提升误检识别 |
| 当前效用代理帧数项饱和，派工选择与路径规则高度重合 | `utility_track_scores.csv` 与 `utility_mechanism_analysis.csv`；帧数项 123/123 为 1；同池重合各 43/45 | 给定已确认任务、时间和候选池的回放诊断。独立闭环的轨迹或路径效应不由这个重合率估计 |
| B4 的主要首要损失为路径预算、非正效用与导航期限 | `loss_breakdown.csv`、`target_loss_details.csv`；66、29、23 | 主三档 216 个真值机会的互斥首要归因；补充观察标签可重叠 |
| 大标定误差和固定匹配容差可共同改变两类计分 | 大偏差场景 B4 有 25/26 个原口径幽灵完成为单一真实来源且定位超差 | 给定生成器来源与冻结 0.72 m 几何口径。仅作分列诊断 |
| 30 s 截断下总时间失去区分度 | 全部 2,688 次正式运行 `mission_step_limit`，时长 30.0 s | 实走路程描述截止前的移动；整项巡检耗时、路径效率与性能需要任务自然终止证据 |
| 两轮探索 SBR 暴露了失配及机会成本，最终 NO-GO | `dev_runs.csv`、`horizon_dev_runs.csv`、`SBR_NO_GO_CLOSURE.md` | 两个开发种子、指定名义模型及失配变体的描述。范围不扩展到所有贝叶斯调度 |
| 校准和现场证据缺失 | `frozen_split.json`、实拍检测缓存和输入门控记录 | 三角色均 data_gap，A4 阻塞；缺少真实缺陷视频跨帧验证、独立最终测试及真机闭环证据 |

[冻结正式档案](../../results/paired_dispatch/stage5_v1-b3d0d6d5f81d/) · [归因档案](../../results/stage6_negative_audit/) · [探索封存](../SBR_NO_GO_CLOSURE.md)
