# Major Revision 修订报告

修订稿为 [manuscript_cn_v2.md](E:/创新创业/Demos/insulator_guardian/paper/manuscript_cn_v2.md)。原稿、原版审计及图件、实验与失败归因档案均独立保留。优先级按是否影响结论解释和可复核性标记。

| 优先级 | 问题 | 处理及正文位置 |
| --- | --- | --- |
| P0 | 论文可能被读成完整感知—动作闭环或新算法稿 | 题目、摘要、§1、§3.1、§9 统一为固定观测流下的调度—运动配对评价。贡献限定为事件链、分阶段评价和失效归因。控制器的位姿反馈止于路径、预算和派工 |
| P0 | “复检完成”可被读成视觉验证 | §3.3 分开到达、采证、独立身份或状态验证，记录到达/停留判定和事件名。§6.2 复核 `burst-10`，保留其幽灵完成及 `reinspected`，新增动作结果验证只列为未来工程 |
| P0 | 真值与任务 ID、分母和重复完成不清 | §3.3 新增事件链图；§4.2 写出建单匹配、离线来源和唯一真值首次完成率。表 1 分列确认、创建、启动、到达和完成；表 4 补列两种匹配类别的各阶段任务总数 |
| P0 | 验收条件不完整 | §4.3 表 2 逐项从协议和哈希一致的分析实现提取。说明 B1/B2 双比较、各主场景非劣效、至少两格联合条件、相关误检额外门槛、常规多数门槛与平局、主族 Holm 和压力场景原始检验的区别。其他压力场景独立门槛与等效判据为协议未定义 |
| P0 | 不显著与等效混淆 | §4.3、§5.1 和 §9 分列 Holm 结果、冻结非劣效和逐比较区间；保留 B4 未通过。§6.2 将幽灵差异定位到派工入口，识别能力未由本实验验证 |
| P0 | 截断路径与时长可能被写成完整效率收益 | 摘要、§3.2、§5.2、§8 分开规划新增路程及实际位姿路程。全量运行时长均达到 30 s，效率、能耗和现场安全未作为结论 |
| P0 | 试探性风险合成分数与正式图混用 | §7 只留一段开发总结及独立技术档案指引。旧 `fig4_sbr_exploratory_dev` 连同复合分数从修订稿中撤下，现有冻结图件未被覆盖。修订稿图 4 是原正式归因图 `fig3_b4_failure_loss_chain`。方法线终止决定落实到论文范围，PER 未进入稿件 |
| P1 | 四类相关工作支撑不足 | §2 四组文献支撑巡检规划、关联、动作结果监测、定位容差及仿真评价。新增文献 4 条，逐条核验记录见下表；旧审计中未核验条目未纳入 |
| P1 | 本地链接与外部复现混淆 | 正文改为材料清单、图件 ID 和归档定位符。作者负责确定公开版本、许可和存档；投稿前可在补充材料中用公共标识替换内部编号 |
| P1 | 数值和反例来源难查 | 复查正式 2,688 次组合、配对差、主要区间、真值及幽灵阶段分解和两条原始日志。核对结果见 [numerical_recheck.md](E:/创新创业/Demos/insulator_guardian/paper/numerical_recheck.md) |

## 两则反例的本地源件

- 反例一为相关误检场景的 `burst-10`。事件、轨迹和检测截止步数均可在同一运行中回读。 [correlated_fp / 3121 / B4 原始事件](E:/创新创业/Demos/results/paired_dispatch/stage5_v1-b3d0d6d5f81d/runs/correlated_fp/3121/B4/events.jsonl.gz)
- 反例二的占位路径已由核实可读的归档定位替代。轨迹的采样最近距离为 0.3004623949 m；第 91 步记录 `task_deadline_elapsed`。 [medium_synthetic_error / 3101 / B4 原始事件](E:/创新创业/Demos/results/paired_dispatch/stage5_v1-b3d0d6d5f81d/runs/medium_synthetic_error/3101/B4/events.jsonl.gz)

## 新增参考文献核验

以下四条已阅读与正文主张对应的原文方法或定义。会议论文无期号；ECCV 另列论文集卷号。原有条目的核验记录仍见 [reference_audit.csv](E:/创新创业/Demos/insulator_guardian/paper/reference_audit.csv)，该文件保留 v1 编号。

| v2 编号及题名、作者 | 出处、年份、卷期及页码 | DOI、核验来源与正文主张 |
| --- | --- | --- |
| ［2］Power Line Inspection Tasks with Multi-Aerial Robot Systems via Signal Temporal Logic Specifications。Giuseppe Silano、Tomas Baca、Robert Penicka、Davide Liuzza、Martin Saska | IEEE Robotics and Automation Letters，2021，6(2)，4169–4176 | §2.1 时序逻辑表达多机巡检任务和轨迹约束，核对 §III–IV。 [DOI](https://doi.org/10.1109/LRA.2021.3068114) · [作者实验室出版记录](https://mrs.fel.cvut.cz/publications) · [作者全文](https://aerial-core.eu/wp-content/uploads/2021/11/Silano2021RAL.pdf) |
| ［5］ByteTrack: Multi-object Tracking by Associating Every Detection Box。Yifu Zhang、Peize Sun、Yi Jiang、Dongdong Yu、Fucheng Weng、Zehuan Yuan、Ping Luo、Wenyu Liu、Xinggang Wang | Computer Vision – ECCV 2022，LNCS 13682，2022，1–21 | §2.2 低分检测框二次关联，输出框和轨迹 ID，核对 §3、算法 1。 [Springer 与 DOI](https://link.springer.com/chapter/10.1007/978-3-031-20047-2_1) · [会议全文](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136820001.pdf) |
| ［6］Plan Execution Monitoring through Detection of Unmet Expectations about Action Outcomes。Juan Pablo Mendoza、Manuela Veloso、Reid Simmons | IEEE ICRA，2015，3247–3252 | §2.3 监测预期与实际观察到的动作效果，核对 §III–IV。 [DOI](https://doi.org/10.1109/ICRA.2015.7139646) · [作者机构书目信息](https://publications.ri.cmu.edu/plan-execution-monitoring-through-detection-of-unmet-expectations-about-action-outcomes) · [作者全文](https://www.cs.cmu.edu/~mmv/papers/15icra-MendozaVelosoSimmons.pdf) |
| ［7］nuScenes: A Multimodal Dataset for Autonomous Driving。Holger Caesar、Varun Bankiti、Alex H. Lang、Sourabh Vora、Venice Erin Liong、Qiang Xu、Anush Krishnan、Yu Pan、Giancarlo Baldan、Oscar Beijbom | IEEE/CVF CVPR，2020，11621–11631 | §2.4 地平面中心距离为检测计分准则，核对 §3.1；仅作评价设计参照。 [IEEE 与 DOI](https://xplorestaging.ieee.org/document/9156412) · [CVF 论文及全文](https://openaccess.thecvf.com/content_CVPR_2020/html/Caesar_nuScenes_A_Multimodal_Dataset_for_Autonomous_Driving_CVPR_2020_paper.html) |

## 反向审查

| 风险 | 修订稿核查结论 |
| --- | --- |
| 暗示感知—动作闭环 | 已收窄。正式视觉输入固定，反馈路径在图 1 单独标明 |
| 到达或停留即有效采证 | 已分开定义，原幽灵完成仍按冻结规则计分 |
| 不显著即等效 | 沿用原验收并明确无等效判据 |
| 幽灵减少证明感知改善 | 用相同确认和建单签名、不同启动数和完成数定位差异 |
| 截断路径是整项效率优势 | 路径和时耗只覆盖 30 s 截断窗口 |
| 本地档案等同外部公开复现 | 正文只说明当前本地可核对的材料和待公开状态 |
| PER、SBR 或 B4 被写成方法贡献 | PER 无正文条目，SBR 仅一段探索性记录，B4 作为未通过冻结验收的对照方案 |

本次审查读过第五阶段正式统计、阶段六 `go_no_go.md`、旧稿与四个原审计文件。PER `DIRECT_APPLICATION / NO_GO` 和 `METHOD_LINE_STOP` 的决定来自本会话；项目目录未定位到同名独立报告，因此未将对话判断作为论文证据。原稿以外仅新增五份修订文件，核对过程只读打开既有实验和档案。
