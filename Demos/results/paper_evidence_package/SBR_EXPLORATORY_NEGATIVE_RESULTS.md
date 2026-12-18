# SBR 探索性负结果汇总（独立呈报，不与正式实验混排）

> **性质声明**：本文件记录单步 `SBR`（分支 `research/sequential-belief-revisit`）与有限时域精确 `SBR`（$H=3, K\le 6$，分支 `research/sequential-belief-horizon`，tag `visionele-sbr-no-go`）在第一轮 **3 个**、第二轮 **4 个**最小开发场景和 **2 个开发种子（`71`、`83`）** 上的**探索性开发结果**。  
> **严禁越界**：本组数据**不是**正式 24-seed 评估结果，不作统计显著性推断，不得与第五阶段 2,688 次正式实验合并统计。最终结论为 **`SBR_FINAL_NO_GO`**，已终止 `SBR` 方法线。

---

## 1. 探索性验证设置

- **复用链路**：完全复用 `detection_cache`、`scheduler`、`pipeline` 与 A*/DWA 闭环；默认配置保持 `legacy_k_confirm` + `fifo`。
- **评价口径不变**：真值匹配半径保持 `0.72 m`，分列 `true_source_loc_exceeded` 与 `pure_bg_ghost`。
- **参数冻结**：第二轮有限时域精确规划未调整第一轮任何观测模型参数或 4 组失配变体（`overconf`、`underconf`、`high_sigma`、`weak_corr`），且已通过 10 组随机实例的独立穷举最优性校验（误差 `< 1e-9`）。

---

## 2. 第二轮四场景配对开发结果（开发种子 `[71, 83]` 均值）

| 场景 | 方法 | 真实复检率 | 幽灵 创/启/完 | 纯背景幽灵 创/启/完 | 定位超差 创/完 | 新增路径(m) | 实现风险 | 规划耗时(ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dev1_correlated_bg_fp` | `B3` | 0.50 | 1.0/0.5/0.5 | 1.0/0.5/0.5 | 0.0/0.0 | 8.40 | 2.50 | — |
| `dev1_correlated_bg_fp` | `B4`（冻结） | 0.75 | 1.0/0.0/0.0 | 1.0/0.0/0.0 | 0.0/0.0 | 5.84 | 1.00 | — |
| `dev1_correlated_bg_fp` | `SBR_1step_nominal` | 0.50 | 1.0/0.0/0.0 | 1.0/0.0/0.0 | 0.0/0.0 | 7.09 | 2.00 | — |
| `dev1_correlated_bg_fp` | `SBR_horizon_nominal` | 0.25 | 1.0/0.5/0.5 | 1.0/0.5/0.5 | 0.0/0.0 | 7.81 | 3.50 | 2.81 |
| `dev1_correlated_bg_fp` | `SBR_horizon_underconf` | 1.00 | 0.0/0.0/0.0 | 0.0/0.0/0.0 | 0.0/0.0 | 7.51 | 0.00 | 1.73 |
| `dev2_loc_error_boundary` | `B3` | 0.00 | 3.0/2.0/1.5 | 1.0/1.0/0.5 | 2.0/1.0 | 5.98 | 5.00 | — |
| `dev2_loc_error_boundary` | `B4`（冻结） | 0.00 | 3.0/1.5/1.0 | 1.0/0.5/0.0 | 2.0/1.0 | 3.16 | 4.50 | — |
| `dev2_loc_error_boundary` | `SBR_1step_nominal` | 0.00 | 3.0/1.5/0.5 | 1.0/0.0/0.0 | 2.0/0.5 | 9.06 | 4.00 | — |
| `dev2_loc_error_boundary` | `SBR_horizon_nominal` | 0.00 | 3.0/2.0/1.0 | 1.0/0.0/0.0 | 2.0/1.0 | 7.74 | 4.00 | 3.84 |
| `dev3_equal_dist_obs_quality` | `B3` | 0.50 | 0.0/0.0/0.0 | 0.0/0.0/0.0 | 0.0/0.0 | 3.38 | 2.00 | — |
| `dev3_equal_dist_obs_quality` | `B4`（冻结） | 0.50 | 0.0/0.0/0.0 | 0.0/0.0/0.0 | 0.0/0.0 | 1.93 | 2.00 | — |
| `dev3_equal_dist_obs_quality` | `SBR_1step_nominal` | 0.50 | 0.0/0.0/0.0 | 0.0/0.0/0.0 | 0.0/0.0 | 1.56 | 2.00 | — |
| `dev3_equal_dist_obs_quality` | `SBR_horizon_nominal` | 0.50 | 0.0/0.0/0.0 | 0.0/0.0/0.0 | 0.0/0.0 | 3.24 | 2.00 | 9.96 |
| `dev4_opportunity_cost` | `B3` | 0.67 | 0.0/0.0/0.0 | 0.0/0.0/0.0 | 0.0/0.0 | 6.48 | 2.00 | — |
| `dev4_opportunity_cost` | `B4`（冻结） | 0.50 | 0.0/0.0/0.0 | 0.0/0.0/0.0 | 0.0/0.0 | 0.46 | 3.00 | — |
| `dev4_opportunity_cost` | `SBR_1step_nominal` | 0.17 | 0.0/0.0/0.0 | 0.0/0.0/0.0 | 0.0/0.0 | 5.56 | 5.00 | — |
| `dev4_opportunity_cost` | `SBR_horizon_nominal` | 0.33 | 0.0/0.0/0.0 | 0.0/0.0/0.0 | 0.0/0.0 | 6.25 | 4.00 | 8.98 |
| `dev4_opportunity_cost` | `SBR_horizon_underconf` | 0.67 | 0.0/0.0/0.0 | 0.0/0.0/0.0 | 0.0/0.0 | 3.88 | 2.00 | 7.33 |

（第二轮保留单步对照，单步与有限时域各有名义和四种失配方案；完整数据见 `Demos/results/sequential_belief_horizon_dev/horizon_dev_runs.csv` 与 `horizon_dev_summary.json`。）

---

## 3. 适用边界与最终 NO-GO 判定

1. **已验证的局部机制边界**：在单点静态测试中，有限时域精确枚举能避免退化为最近目标并在预算紧约束下考虑多目标序列总风险；在 `dev3` 等距闭环中，名义 `SBR` 优先选择不确定目标 `object-1`（与 `B4` 选高置信度 `object-0` 相反）。
2. **闭环失效与停止原因**：
   - 有限时域精确规划未解决 30 s 固定任务时限下的路径/时间挤占（`dev1` 名义真实复检率降至 `0.25`，`dev4` 仅 `0.33`，均低于 `B3`/`B4`）；
   - 多步前瞻在 `dev1` 中过早将尚未被负观测排除的相关误检编入序列，导致纯背景幽灵启动/完成从 `0.0/0.0` 恶化为 `0.5/0.5`；
   - 有利表现高度依赖挑选特定失配参数 `mismatch_underconf`，缺乏跨失配鲁棒性。

对应图表：[fig4_sbr_exploratory_dev.png](figures/fig4_sbr_exploratory_dev.png)
