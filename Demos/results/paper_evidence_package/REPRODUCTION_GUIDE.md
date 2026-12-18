# 复现指南（Reproduction Guide）

## 1. 环境与默认配置

- **操作系统**：Windows 11 (`Windows-11-10.0.26300-SP0`)
- **Python 虚拟环境**：`E:\创新创业\.venv\python.exe`（Python 3.12.16）
- **关键依赖**：`numpy 2.5.4`、`scipy 1.18.1`、`pandas 3.1.0`、`torch 2.9.1+cu126`、`ultralytics 8.4.192`、`opencv-python 5.0.0.93`、`PyYAML 6.0.3`、`pytest 9.2.0`、`matplotlib 3.11.2`（完整 `pip freeze` 见 `Demos/results/research_freeze_20261204_203416/ENVIRONMENT.txt`）
- **默认配置**：`Demos/insulator_guardian/configs/decision.yaml` 保持 `confirmation_mode: legacy_k_confirm` + `policy: fifo`；无正式发布温度校准器（`calibrator_path: null`）。

## 2. 版本与只读档案标识

| 节点 | 分支 | Commit SHA | 本地 Annotated Tag | 协议 / 清单标识 |
| --- | --- | --- | --- | --- |
| 冻结基线（`FROZEN_NO_GO`） | `main` | `a2f1e882286ac14f33da12537de6483b53658218` | `visionele-no-go-frozen` | `research_freeze_20261204_203416` (`FROZEN_VERIFIED`) |
| 第五阶段正式协议 | — | `d72254b5d9366c8707181a1d343cd42eb4b5fac6` | — | `protocol_hash: b3d0d6d5f81d74af6113200b3aa1896f0b7155ce40ce07536ba557b59f220f1e`（6,090 文件） |
| SBR 探索封存（`SBR_FINAL_NO_GO`） | `research/sequential-belief-horizon` | `b99195849ce5a845371b60d5eb46a50e5423ac7a` | `visionele-sbr-no-go` | `sbr_closure_verification.json` (`SBR_CLOSURE_VERIFIED`, 15/15 文件) |

（所有 tag 均为本地标签，未执行任何远程 `git push`。）

## 3. 只读测试与校验命令

以下所有命令工作目录均为 `E:\创新创业\Demos\insulator_guardian`：

### 完整回归测试（218 passed, 1 skipped, 0 failed）

```powershell
../../.venv/python.exe -m pytest tests -p no:cacheprovider -rs
```

### 仅运行 SBR 信念、失配与有限时域穷举一致性测试（19 passed）

```powershell
../../.venv/python.exe -m pytest tests/test_sequential_belief_revisit.py tests/test_sequential_horizon.py -p no:cacheprovider -rs
```

### 第五阶段 6,090 文件清单只读核验

```powershell
../../.venv/python.exe -c "from pathlib import Path; from scripts.audit_stage5_failure import check_manifest; p=Path('../results'); print(check_manifest(p/'stage6_negative_audit/baseline_manifest.json', p/'paired_dispatch/stage5_v1-b3d0d6d5f81d'))"
```

### 禁止默认执行的命令

- 严禁重新运行或覆盖 `stage5_v1-b3d0d6d5f81d`、`stage6_negative_audit`、`research_closure_no_go`、`research_freeze_20261204_203416`、`sequential_belief_dev`、`sequential_belief_horizon_dev`；
- 严禁启动正式 24-seed `SBR` 实验或拟合正式温度校准器（受 `data_gap` 与 `NO-GO` 门控）。

## 4. 从归档重建论文表图

```powershell
../../.venv/python.exe scripts/build_paper_package.py
```

入口读取已保存的正式、归因及开发 CSV／JSON，输出论文派生表、四组图和 [运行计数核验报告](RUN_COUNT_VERIFICATION.md)。

## 5. 结果目录结构

```text
Demos/results/
├── paired_dispatch/stage5_v1-b3d0d6d5f81d/   # [只读] 第五阶段 2,688 次正式运行与统计（6,090 文件）
├── stage6_negative_audit/                    # [只读] 第六阶段归因审计与 108 次开发验证（257 文件）
├── research_closure_no_go/                   # [只读] NO-GO 收尾核验记录
├── research_freeze_20261204_203416/          # [只读] FROZEN_VERIFIED 总清单与环境记录
├── confidence_calibration/                   # [只读] 数据泄漏审计与 frozen_split.json (data_gap)
├── sequential_belief_dev/                    # [只读] 第一轮单步 SBR 开发验证（3 场景 × 2 种子）
├── sequential_belief_horizon_dev/            # [只读] 第二轮有限时域 SBR 开发验证（4 场景 × 2 种子）
└── paper_evidence_package/                   # 本论文证据包
    ├── PAPER_EVIDENCE_MATRIX.md
    ├── FORMAL_RESULTS_TABLES.md
    ├── FAILURE_TAXONOMY.md
    ├── SBR_EXPLORATORY_NEGATIVE_RESULTS.md
    ├── REPRODUCTION_GUIDE.md
    ├── PAPER_OUTLINE.md
    ├── sbr_closure_manifest.json
    ├── sbr_closure_verification.json
    ├── pytest-sbr-closure.txt
    └── figures/ (fig1..fig4 in PNG & PDF)
```
