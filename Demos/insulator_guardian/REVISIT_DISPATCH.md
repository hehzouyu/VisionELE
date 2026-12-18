# 复检收益与路径代价调度

本文件记录策略实现与第四阶段 smoke。后续正式配对实验中 B4 未通过验收，当前调度模块保留为工程资产。[第五阶段结果](STAGE5_NEGATIVE_RESULTS.md) · [恢复条件](NO_GO_CLOSURE.md)

## 配置与任务边界

现有默认仍为 `scheduler.confirmation_mode: legacy_k_confirm`、`scheduler.policy: fifo`。FIFO 取缺陷队列首项，原机位选择仍为第一个有合格机位的半径内按欧氏距离挑选。B3 的 `nearest` 与 B4 的 `utility` 显式开启 `target_lifecycle`，共用观测、候选确认、任务创建、地图、速度模型、预算与机位枚举。第五阶段 B1／B2 使用受控的旧确认接入方式。详见[配对协议与复现入口](PAIRED_DISPATCH.md)。

```yaml
scheduler:
  confirmation_mode: target_lifecycle
  policy: utility  # B3 用 nearest，B4 用 utility
  target_lifecycle:
    evidence_source: raw_confidence
  utility:
    benefit_provider: raw_evidence_heuristic
```

生命周期先确认并建单。调度只给仍为 `confirmed` 且任务状态为 `created` 的目标排序。选中后用同一任务 ID 提交实际机位，导航开始时预留预算并锁定任务，直到完成、取消或超时。只有现有导航完成事件才会标记 `reinspected`。配置了观测停留时，到达后需连续静止达到对应时长。负收益或超预算可以让一个已建任务继续待办，固定巡检点仍可执行。

## 代价与效用

效用为 `U = ΔB × R_risk − λ1 C_path − λ2 C_time − λ3 C_collision`。

| 项 | 定义与单位 |
| --- | --- |
| `ΔB` | 启发式收益代理。`E/(E+τ) × min(N/K,1) × 2^{−a/H}`，其中 E 是已按窗口和半衰期加权的原始置信度证据和，τ 是确认总证据阈值，N 是累计不同帧数，K 是确认帧数门槛，a 是距最后观测的秒数，H 是证据半衰期（秒）。结果是无量纲 `heuristic_score`，范围 [0,1] |
| 可观测性 | 机位须在规划地图可通行，且原图到估计缺陷点的视线无遮挡。当前以此为几何门控，合格机位共享同一目标收益代理 |
| `R_risk` | 按检测类别配置的无量纲优先级。默认两个缺陷类别均为 1。类别由观测证据确定 |
| `C_path` | `ΔL / distance_normalization`。设起点为 S、机位为 v、下一固定巡检点为 A，`ΔL=max(0,L(S,v)+L(v,A)−L(S,A))`，各 L 和 ΔL 均以米计 |
| `C_time` | `Δt / time_normalization`。其中 `Δt=ΔL/(DWA.v_max×speed_fraction)+observation_duration+rotation_duration`，各时间项以秒计。停留用实际静止计时执行；旋转项仅供预测，默认 0 |
| `C_collision` | 路线级风险不可用，日志为 `null`，配置强制 λ3 为 0。DWA 的短窗口避障及实际碰撞、最小间距仍由原导航与事后评价处理 |

路线估计使用执行规划器的 A*、平滑配置和膨胀地图，保留实际起终点并对折线做通行检查。查不到任一路段即拒绝。无后续巡检点时，返回段和基线为 0，复检去程全计入新增路径。当前只比较返回下一巡检点的代价，到达后沿既有巡检队列继续。路线长度只在一次选择中按精确起终点复用，机器人移动后的下一轮重新计算。

`nearest` 按 A* 去程距离排序。`utility` 按 U 降序，默认要求 `U > 0`；`require_positive: false` 才允许非正效用。两者都拒绝不可达及超预算机位，平局按稳定目标 ID 和机位 ID 排序。每任务按欧氏距离稳定预筛 `max_candidates` 个几何合格机位，所有进入 A* 的结果和预筛遗漏数量均留日志。正式实验需冻结该上限，因为它会影响路线搜索覆盖。

预算是整次调度中**估计的累计新增**米数和秒数，在任务开始时预留，取消或超时不返还。它不等同于实测总路线或任务时间的硬上限。平均速度、旋转、动态障碍及到点后相机成像尚无独立实测模型，预算参数需在正式实验前冻结。

## 后续校准及验证入口

正式温度校准仍有 `data_gap`。本阶段使用 `raw_confidence` 和 `raw_evidence_heuristic`，没有缺陷存在概率或熵减模型。补齐正式数据后，可令生命周期与收益提供器均使用 `calibrated_probability`，配置 `calibrator_path`、`calibrator_hash` 和 `frozen_split_path`，并输入同一校准文件派生的检测缓存。冻结划分、分组版本、文件哈希或观测校准哈希不匹配都会报错。未来提供器使用校准后的检测框正确性分数的加权平均作为收益代理，路线代价与预算逻辑共用当前实现。

在 `Demos/insulator_guardian` 执行。输出目录需为新目录：

```powershell
../../.venv/python.exe scripts/smoke_revisit_dispatch.py --output ../results/revisit_dispatch/stage4_verified_smoke
```

输出 `summary.json` 与 A／B／C 三个 JSONL 台账。A 验证高证据、低绕路的选择；B 验证隔墙近目标拒绝和可达目标选择；C 验证全超预算时继续固定巡检。上述用例只检查实现。正式 B0–B4 对比还需冻结共享的生命周期参数、观测与噪声输入、地图与初始位姿、机位上限、速度及停留估计、路径与时间预算、风险权重、效用权重和配对种子。
