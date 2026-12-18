# 可复用工程资产

这些模块保留为工程基础设施。算法有效性及证据范围见[研究状态](PROJECT_RESEARCH_STATUS.md)和[第五阶段负结果](STAGE5_NEGATIVE_RESULTS.md)。

以下命令以 `Demos/insulator_guardian` 为工作目录，使用工作区根目录的 `.venv`。测试可用 `../../.venv/python.exe -m pytest <测试路径> -p no:cacheprovider -rs` 执行。

| 资产 | 模块与功能入口 | 对应测试 | 复现说明 |
| --- | --- | --- | --- |
| `detection_cache` | [缓存结构与读取器](src/integration/detection_cache.py)，[一次推理入口](scripts/cache_detections.py) | [缓存测试](tests/test_detection_cache.py) | [输入规范和生成命令](DETECTION_CACHE.md)。支持读取已有图像和视频缓存、保留空帧及来源信息 |
| `target_lifecycle` | [生命周期](src/decision/target_lifecycle.py)，[离线回放](scripts/replay_target_lifecycle.py) | [生命周期与去重测试](tests/test_target_lifecycle.py) | [状态、显式配置和回放命令](TARGET_LIFECYCLE.md)。视频回放作为输入处理验证 |
| `revisit_policy` | [复检策略](src/decision/revisit_policy.py)、[调度器](src/decision/scheduler.py)与[A* 路线估计](src/decision/planner.py)，[合成 smoke 入口](scripts/smoke_revisit_dispatch.py) | [策略测试](tests/test_revisit_policy.py)、[调度器测试](tests/test_scheduler.py)、[规划及闭环测试](tests/test_planner.py) | [效用、预算、默认策略和 smoke 命令](REVISIT_DISPATCH.md) |
| `paired_dispatch` | [闭环输入与评价](src/integration/paired_dispatch.py)，[配对 runner](scripts/run_paired_dispatch.py)，[统计与制图](scripts/analyze_paired_dispatch.py) | [配对运行测试](tests/test_paired_dispatch.py) | [既有实验命令和输出规则](PAIRED_DISPATCH.md)。当前只读命令见下节，正式入口仅留档 |
| `source_groups` | [来源分组与冻结划分](src/vision/source_groups.py)，[分组脚本](scripts/group_calibration_images.py)，[数据审计入口](scripts/audit_calibration_data.py) | [来源分组测试](tests/test_source_groups.py) | [分组、去重和冻结命令](CONFIDENCE_CALIBRATION.md#同源分组与冻结划分)。来源未确认的组保留 `needs_review` |
| `confidence_calibration` | [单参数校准和匹配](src/vision/confidence_calibration.py)，[拟合／评价／应用入口](scripts/calibrate_confidence.py) | [校准测试](tests/test_confidence_calibration.py) | [协议与命令](CONFIDENCE_CALIBRATION.md)。正式校准和评价仍受 `data_gap` 门控 |
| failure audit | [只读归因脚本](scripts/audit_stage5_failure.py)，[开发验证入口](scripts/run_stage6_development.py)，[开发配置](configs/stage6_development.yaml) | [归因回归测试](tests/test_stage5_failure_audit.py) | [历史归因报告](../results/stage6_negative_audit/stage5_failure_analysis.md)和[开发协议](../results/stage6_negative_audit/development/protocol.json) |

## 只读复现命令

完整测试（包含最小单元及合成测试）：

```powershell
../../.venv/python.exe -m pytest tests -p no:cacheprovider -rs
```

读取一个已有运行的压缩事件日志，从冻结协议和真值文件重算指标。此命令不启动控制或导航，也不写入档案：

```powershell
@'
import json
from pathlib import Path
from scripts.run_paired_dispatch import journal_read
from src.integration.paired_dispatch import metrics_from_journal

root = Path("../results/paired_dispatch/stage5_v1-b3d0d6d5f81d")
protocol = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
journal = journal_read(root / "runs/correlated_fp/3121/B4/events.jsonl.gz")
truth = json.loads((root / "inputs/correlated_fp/3121/truth.json").read_text(encoding="utf-8"))["truth"]
print(metrics_from_journal(protocol, journal, truth))
'@ | & ../../.venv/python.exe -
```

检查第五阶段原始档案清单：

```powershell
../../.venv/python.exe -c "from pathlib import Path; from scripts.audit_stage5_failure import check_manifest; p=Path('../results'); print(check_manifest(p/'stage6_negative_audit/baseline_manifest.json', p/'paired_dispatch/stage5_v1-b3d0d6d5f81d'))"
```

所有含 `--output` 的生产入口应指向新的目录或文件。正式实验入口、独立校准拟合、开发参数搜索保留供获准恢复后使用。本次收尾仅运行测试与只读校验。字段解释与退出条件见[停止与恢复说明](NO_GO_CLOSURE.md)。
