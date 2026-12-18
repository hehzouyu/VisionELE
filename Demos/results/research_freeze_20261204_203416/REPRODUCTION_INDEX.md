# VisionELE 冻结快照只读复现索引

- **freeze_id**: `research_freeze_20261204_203416`
- **冻结状态**: `FROZEN_NO_GO`
- **Git Commit**: `a2f1e882286ac14f33da12537de6483b53658218` (`main`)
- **Git Tag**: `visionele-no-go-frozen`

以下只读验证命令不会修改第五、第六阶段原始档案，也不会启动新的仿真或训练。

## 1. 完整测试命令

- **工作目录**: `E:\创新创业\Demos\insulator_guardian`

```powershell
../../.venv/python.exe -m pytest tests -p no:cacheprovider -rs
```

预期记录：`199 passed, 1 skipped`（`tests/test_enhanced.py:165` 因环境已安装 `torch` 按预期跳过）。

## 2. 检测缓存读取验证命令

- **工作目录**: `E:\创新创业\Demos\insulator_guardian`

```powershell
../../.venv/python.exe -c "from src.integration.detection_cache import load_detection_cache; c = load_detection_cache('../results/detection_cache/dalekovod_3fps.detections.json'); print(c.source_type, len(c.frames), c.weight_sha256)"
../../.venv/python.exe -c "from src.integration.detection_cache import load_detection_cache; c = load_detection_cache('../results/detection_cache/fbid_stage1_smoke.detections.json'); print(c.source_type, len(c.frames), c.weight_sha256)"
```

## 3. 第五阶段只读复算与清单核验命令

- **工作目录**: `E:\创新创业\Demos\insulator_guardian`

核验第五阶段 6,090 个封存文件与 `baseline_manifest.json` 一致性：

```powershell
../../.venv/python.exe -c "from pathlib import Path; from scripts.audit_stage5_failure import check_manifest; p=Path('../results'); print(check_manifest(p/'stage6_negative_audit/baseline_manifest.json', p/'paired_dispatch/stage5_v1-b3d0d6d5f81d'))"
```

从单个原始压缩事件日志与冻结协议只读复算指标（不写入任何档案）：

```powershell
@'
import json
from pathlib import Path
from scripts.run_paired_dispatch import journal_read
from src.integration.paired_dispatch import metrics_from_journal

root = Path('../results/paired_dispatch/stage5_v1-b3d0d6d5f81d')
protocol = json.loads((root / 'protocol.json').read_text(encoding='utf-8'))
journal = journal_read(root / 'runs/correlated_fp/3121/B4/events.jsonl.gz')
truth = json.loads((root / 'inputs/correlated_fp/3121/truth.json').read_text(encoding='utf-8'))['truth']
print(metrics_from_journal(protocol, journal, truth))
'@ | & ../../.venv/python.exe -
```

## 4. 第六阶段只读审计命令

- **工作目录**: `E:\创新创业\Demos\insulator_guardian`

运行第六阶段归因回归测试（只读）：

```powershell
../../.venv/python.exe -m pytest tests/test_stage5_failure_audit.py -p no:cacheprovider -rs
```

若需重新运行只读归因脚本，必须显式指向新的临时输出目录（严禁覆盖 `../results/stage6_negative_audit`）：

```powershell
../../.venv/python.exe scripts/audit_stage5_failure.py --stage5-dir ../results/paired_dispatch/stage5_v1-b3d0d6d5f81d --output ../results/_readonly_recheck_tmp
```

## 5. 禁止默认执行的正式实验与训练命令

在 `FROZEN_NO_GO` 状态下，**禁止默认执行**以下会触发新实验、重新训练、调参或写盘覆盖的入口；仅在满足 `FROZEN_STATE.md` 全部恢复条件并新建分支与新输出目录后方可评估启用：

- **工作目录**: `E:\创新创业\Demos\insulator_guardian`
  - `../../.venv/python.exe scripts/run_paired_dispatch.py ...`（禁止在第五阶段原目录重跑或追加）
  - `../../.venv/python.exe scripts/run_stage6_development.py ...`（禁止在第六阶段原目录重跑或调参）
  - `../../.venv/python.exe scripts/train_vision.py ...`（禁止重新训练模型权重）
  - `../../.venv/python.exe scripts/calibrate_confidence.py fit ...` / `evaluate ...`（当前 `data_gap` 门控阻止正式校准）
  - `../../.venv/python.exe scripts/cache_detections.py ...`（禁止覆盖既有检测缓存）
