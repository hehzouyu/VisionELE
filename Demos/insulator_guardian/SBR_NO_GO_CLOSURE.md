# SBR 探索性开发封存与最终 NO-GO 说明

**当前状态：`SBR_FINAL_NO_GO`（已终止 SBR 算法线开发并封存证据）**

本说明记录 VisionELE 在冻结基线（`FROZEN_NO_GO`，tag `visionele-no-go-frozen`）之后，围绕“目标级信念更新与序贯复检（Sequential Belief Revisit, SBR）”开展的两轮探索性开发、验证结果、停止判定与可复用工程组件。

---

## 1. 证据口径边界（严格区分）

- **正式配对实验（已冻结只读）**：`B0`—`B4` 及消融 `A1`—`A3` 在第五阶段完成 **2,688 次正式运行**（24 个独立评估种子，含 Holm 多重比较校正与非劣效检验），另有第六阶段 **108 次开发验证**。档案位于 `Demos/results/paired_dispatch/stage5_v1-b3d0d6d5f81d/` 与 `Demos/results/stage6_negative_audit/`。
- **探索性开发实验（本轮封存）**：单步 `SBR`（分支 `research/sequential-belief-revisit`）与有限时域精确规划 `SBR`（分支 `research/sequential-belief-horizon`）仅在 **3—4 个最小开发场景** 和 **2 个开发种子（`71`、`83`）** 上开展小规模配对验证，且观测模型参数为仿真假设，未进行正式 24-seed 评估，亦无统计显著性宣称。
- **严禁合并统计**：二者不得混排或合并计算指标，不得将 `SBR` 或有限时域 `SBR` 描述为经过正式验证的有效方法。

---

## 2. 两轮开发假设与实现

### 第一轮：目标级信念更新 + 单步期望误判风险复检（分支 `research/sequential-belief-revisit`）

- **针对问题**：旧 `B4` 的观测证据饱和、相邻帧相关误检重复累积、固定关联半径对定位误差不自适应。
- **实现模块**：
  - `src/decision/sequential_belief.py`：维护缺陷存在对数几率（仿真似然比模型，不把原始 `confidence` 直接当缺陷概率）、二维位置均值与 2×2 协方差（Kalman 更新）、最近观测时间、基于时间/视角/空间重叠的显式相关折扣（保留全部原始观测记录）、`candidate`/`confirmed`/`rejected`/`decayed`/`reinspected` 五状态、正/负观测更新与马氏距离内部关联。
  - `src/decision/sequential_revisit.py`：基于单步期望误判风险减少量（Bayes VoI）决策，路径与时间作为硬约束，不使用 $\lambda$ 权重搜索。
  - `src/decision/scheduler.py`：仅通过显式实验配置 `confirmation_mode: sequential_belief`、`policy: sequential_risk` 启用；默认配置仍保持 `legacy_k_confirm` + `fifo`。
- **第一轮结论（NO-GO）**：在 `dev3` 等距场景验证了不退化为最近目标且与 `B4` 排序机制不同；但在 30 s 固定时限下忽略机会成本，优先选择远端不确定目标导致 `dev1` 真实复检率低于 `B4`（0.50 vs 0.75），且对参数失配敏感。

### 第二轮：有限时域精确规划修正机会成本（分支 `research/sequential-belief-horizon`）

- **针对问题**：仅修正第一轮暴露的“单步 VoI 忽略机会成本”结构性问题；固定全部观测模型参数与 4 组失配变体，不调参、不引入 $\lambda$ 权重、不改变真值匹配半径（保持 `0.72 m`）。
- **实现模块**：
  - `src/decision/sequential_horizon.py`：在候选目标 $K \le 6$、时域 $H = 3$ 条件下精确枚举全部合法复检动作序列（含 `no_dispatch` 空序列），以 $2^m$ preposterior 观测分支计算规划期末期望总 Bayes 误判风险，严禁同一目标重复计入证据，总新增路径与总时间作为硬约束。
  - `src/decision/scheduler.py`：新增显式实验策略 `policy: sequential_horizon`。
- **正确性验证**：`tests/test_sequential_horizon.py` 全部 7 项测试通过（零预算不派工、不可达目标排除、分支概率和恒为 1、10 组随机实例与独立穷举最优值误差 `< 1e-9`、禁止重复计入同一目标证据、远端高不确定 vs 双近端机会成本单测、同输入确定性）。

---

## 3. 四个最小开发场景结果与停止条件触发

固定开发种子 `[71, 83]`、真值匹配半径 `0.72 m`、原观测模型名义参数与 4 组失配变体（`overconf`、`underconf`、`high_sigma`、`weak_corr`），结果归档于 `Demos/results/sequential_belief_dev/` 与 `Demos/results/sequential_belief_horizon_dev/`：

1. **`dev1_correlated_bg_fp`**：有限时域名义 `SBR` 真实复检率降至 **0.25**（低于单步 `SBR` 0.50 与冻结 `B4` 0.75），纯背景幽灵启动/完成从 `0.0/0.0` **恶化至 `0.5/0.5`**（因多步规划在负观测核销前将相关误检编入 2 步序列），实现风险升至 3.50；仅 `mismatch_underconf` 达到 1.00 / 0.0 幽灵。
2. **`dev2_loc_error_boundary`**：真实缺陷定位误差处于 `0.735～0.916 m`、评价半径维持 `0.72 m`，正确分列真实来源定位超差（创建 2.0）与纯背景幽灵（创建 1.0，启动 0.0）；但名义新增路径 `7.74 m` 仍显著高于 `B4`（`3.16 m`）。
3. **`dev3_equal_dist_obs_quality`**：名义与 3 组失配变体优先选择不确定性更高的 `object-1`（与 `B4` 选 `object-0` 相反），验证机制未退化为高置信度偏置；但 `underconf` 变体因确认时序改变翻转回 `object-0`，且真实复检率仍为 0.50。
4. **`dev4_opportunity_cost`**：1 个远端高不确定目标与 2 个近端目标竞争（路径硬预算 `6.5 m`）。名义有限时域 `SBR` 真实复检率仅从单步 `0.17` 升至 `0.33`，仍先派远端目标（`far,near-1`），劣于 `B3`（0.67）与 `B4`（0.50）；仅 `mismatch_underconf` 达到 `0.67`。

### 触发的最终停止条件

- **未在闭环中解决路径/时间挤占问题**（`dev1` 0.25、`dev4` 0.33 均低于基线）；
- **有利结果依赖挑选特定失配参数**（仅 `mismatch_underconf` 表现有利，名义参数与其余失配变体不成立）；
- **幽灵指标出现不可接受恶化**（`dev1` 纯背景幽灵启动/完成由 `0.0/0.0` 恶化为 `0.5/0.5`）。

因此判定 **最终 `NO-GO`**，终止 `SBR` 方法线开发，不再调整 $H$、$K$、观测模型或评价口径，不启动正式 24-seed 实验。

---

## 4. 可复用资产

- [sequential_belief.py](src/decision/sequential_belief.py)：目标级 2D 高斯协方差、马氏距离关联与显式相关观测折扣模块（仅作仿真与工程组件）。
- [sequential_revisit.py](src/decision/sequential_revisit.py) 与 [sequential_horizon.py](src/decision/sequential_horizon.py)：单步 Bayes VoI 与 $H\le 3, K\le 6$ 精确 preposterior 序列枚举器（通过独立穷举验证）。
- [test_sequential_belief_revisit.py](tests/test_sequential_belief_revisit.py) 与 [test_sequential_horizon.py](tests/test_sequential_horizon.py)：19 项单元测试、参数失配压力测试与穷举一致性测试（全量回归 218 通过、1 预期跳过、0 失败）。
- [sequential_belief_dev.yaml](configs/sequential_belief_dev.yaml)、[run_sequential_belief_dev.py](scripts/run_sequential_belief_dev.py)、[run_sequential_belief_horizon_dev.py](scripts/run_sequential_belief_horizon_dev.py) 及对应开发结果目录。
- 关联冻结文档：[FROZEN_STATE.md](FROZEN_STATE.md) · [PROJECT_RESEARCH_STATUS.md](PROJECT_RESEARCH_STATUS.md) · [NO_GO_CLOSURE.md](NO_GO_CLOSURE.md)
