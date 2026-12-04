# 绝缘卫士 · 工作计划与进度

> 位置：`E:\创新创业\Demos\WORKLOG.md`。按时间倒序，最新在上；每条写清「做了什么 / 现在的状态 / 下一步怎么接」。

## 2026-10-29（真实样本训练线）

### 目标

用户要求：解决「训练样本 + 训练本身」的问题，使能进阶增强模块；先找真实样本，尽量用真实样本训练，样本统一放 `E:\创新创业\Demos\训练样本`。

### 训练结果（真实样本，两 seed 对照）

| run | 权重 | val mAP@0.5 | val mAP@0.5:0.95 | test mAP@0.5 | test mAP@0.5:0.95 |
| --- | --- | ---: | ---: | ---: | ---: |
| `real_baseline_v8n`（yolov8n，seed 0） | `results/runs/real_baseline_v8n/weights/best.pt` | 0.9112 | 0.5999 | 0.9056 | 0.6086 |
| `real_baseline_v8n_s1`（seed 1） | `results/runs/real_baseline_v8n_s1/weights/best.pt` | 0.9161 | 0.6069 | 0.9167 | 0.6086 |
| `real_ca_v8n`（+CoordAtt@SPPF，seed 0） | `results/runs/real_ca_v8n/weights/best.pt` | 0.9172 | 0.6075 | 0.9031 | 0.6013 |
| `real_ca_v8n_s1`（seed 1） | `results/runs/real_ca_v8n_s1/weights/best.pt` | 0.9124 | 0.6024 | 0.9168 | 0.6089 |

两 seed 均值：基线 val 0.9137 / test 0.9112；CA val 0.9148 / test 0.9100。
差值（CA − 基线）= val **+0.12pt**、test **−0.12pt**，而同配置内的 seed 间极差是 0.48–0.49pt。

逐类 mAP@0.5（val / test，CA s0 / s1）：normal 0.995/0.995、flashover 0.804/0.813、0.818/0.835、
broken 0.953/0.901、0.924/0.921；基线同口径在 0.995、0.800/0.820、0.938/0.902 附近。

> 口径：**在该数据量、该超参、该注入位置（SPPF 之后）下，CA 与基线没有可区分的差异**。
> 差值小于 seed 噪声，不能写成「CA 提升了 mAP」，也不能反过来说「CA 无效」——
> 只能说这组对照没测出增益。要做增益结论，需要：更多缺陷样本（尤其 flashover 只有 ~1700 框）、
> 换注入位置（Backbone 各 C2f 输出，而非只挂 P5 入口）、或换更大骨干。
> flashover 一直是短板（0.80–0.84），报告里值得单独说明。

评测产物：`results/benchmarks/vision_eval_{real_baseline_v8n,real_ca_v8n,real_baseline_v8n_s1,real_ca_v8n_s1}_{val,test}.{json,md}`。


### 已完成

1. **真实数据集落盘**：FBID（github.com/xxlree/FBID，EPL-2.0），1600 张真实巡检照片
   （train 1280 + test 320），落在 `训练样本/FBID/raw`，下载脚本与产物见 `.tmp_ds/download_fbid.py`，
   文件数校验 3200/3200 全部到位。
2. **类别重映射 + 划分**：`scripts/prepare_dataset.py` 把 FBID 的
   `0 pollution_flashover / 1 broken / 2 insulator` 映射到项目
   `0 normal / 1 flashover / 2 broken`，按「是否含缺陷」分层切出 val 128 张，
   产物在 `训练样本/FBID/yolo`（含 `data.yaml`、`dataset_stats.json`、`preview_gt.jpg`）。
   类别统计：train 1331/1729/823，val 149/212/78，test 352/507/192。
3. **数据说明**：`训练样本/FBID/README.md`（来源、许可证、映射表、统计、注意点）。
4. **训练环境已就绪**：`.venv` 里装好 torch 2.9.1+cu126 / torchvision 0.24.1+cu126 /
   ultralytics 8.4.192 / numpy 2.5.4 / opencv 5.0.0.93 / polars 1.30.0 等（CUDA 可用，
   识别到 RTX 4090 Laptop 16GB）。装包全部走 `.tmp_pip/wheel_install.py`（wheel 本质是
   zip，直接解到 site-packages），因为 pip 在受限令牌下连 `--target` 都会 `WinError 5`。
5. **基线 + CA 各 60 epoch × 2 seed 跑完**（batch 32、`--cache ram`，约 20–40 s/epoch；
   RAM 缓存把单 epoch 从 100 s 压到 40 s）。`evaluate()` 的逐类指标已修（按
   `box.ap_class_index` 对齐，之前 per_class 恒为空）；评测文件名带 run 名 + split。
6. **`train_vision.py` 新增 `--seed`**，`train()` 透传 seed。
7. **修掉一个会让 CA 对照失效的 bug**：Ultralytics 的 `Model.train()` 会按 yaml 重建
   `DetectionModel` 并重新载入预训练权重，原先在 `YOLO(...)` 实例上注入的 CoordAtt
   包装层被丢掉了——第一轮的「CA 模型」其实就是基线（参数量 3,138,489，第 9 层是 SPPF）。
   现在在 `DetectionTrainer.get_model()` 里注入（`src/vision/train.py` 的 `_ca_trainer()`），
   权重里能看到 `CoordAttWrapper`，参数量 3,145,161。
8. **`scripts/train_cdcgan.py` 跑通**（真实缺陷裁剪 64×64，hinge + 谱归一化）。
   60 epoch 用时 34 s、300 epoch 用时 552 s，产物 `results/enhanced/cdcgan_20261029{,_300e}/`。
   生成样本仍是低频色块，**不能当增广数据用**，只作为「管线可跑」的证据。
9. **`scripts/run_enhanced.py` 32×32 全量**（3883 个真实标注框裁剪）：
   freq 空间 40.78% → CWT/VMD 融合 38.98%（**−1.80 pt，负结果**）；
   graph（MSA-GCN，20% 标签）acc_all 45.71% / 无标签 46.35%，loss 1.141→0.872；
   cdmth 5-shot 42.56%±5.28%、10-shot 45.91%±2.68%。报告：`results/enhanced/enhanced_report.md`。

### 文档与基准已收尾

- CA 消融与增强模块数字已写进 `results/README.md` 和 `insulator_guardian/README.md`
  （口径第 8、9 条）。
- 视觉延迟已测（`results/benchmarks/vision_latency_20261029.{json,md}`）：
  mean 13.11 ms / p50 12.45 / p95 16.66 / max 23.41（640×640、batch 1、4090）。

### 还能往下做的

1. **CA 要出结论得换实验条件**：现配置下 CA 与基线差 ≤0.12pt、小于 seed 噪声。
   可试：把 CoordAtt 挂到 Backbone 每个 C2f 输出（不止 P5 入口）、增大 epoch/模型、
   或只针对 flashover 类做消融（该类 mAP 只有 0.80–0.84，是短板）。
2. **补 flashover 样本**：FBID 里 flashover 与污秽混标，若决赛现场有真实缺陷图，
   优先补进来；或对 flashover 做小目标/低对比度增广。
3. `scripts/train_cdcgan.py` 若要出「可用于增广」的样本，需要更多 epoch + 更强判别器
   （或换 diffusion），当前 4090 上 300 epoch 仍欠拟合。

### 增强模块结果（真实裁剪，模块级实验）

| 模块     | 指标                       |                          数值 | 结论                |
| ------ | ------------------------ | --------------------------: | ----------------- |
| freq   | 最近类中心 acc（空间 → +CWT/VMD） |             40.78% → 38.98% | 频域融合在本组数据上是负增益    |
| graph  | MSA-GCN acc（全节点 / 无标签）   |             45.71% / 46.35% | 三个模块里判别性最好，依赖同类成簇 |
| cdmth  | 5-shot / 10-shot         | 42.56%±5.28% / 45.91%±2.68% | 少样本基线可测，可直接做对照    |
| cdcgan | 生成样本                     |           1200/2400 通过中心距筛选 | 管线通、质量未收敛，不可直接增广  |

> 3 类随机基线 33%。这些数字来自 64×64 裁剪上的手工块统计特征与 numpy 实现，
> 用来说明「模块在真实数据上跑得通、有可测判别性」，不等于接进 YOLO 主干后的端到端增益。

### flashover 补充实验（E2/E3/E4）

短板是 flashover（CA s0 val/test mAP50 0.804/0.813）。先补这一类数据，再谈换注入位置。

**外部数据调研结论（2026-10-29）**

- 能拿到的公开集几乎都是同一批图的再分发：`zxc060413/Insulator-defect_yolo_format`
  （release v1.0.0，1688 张、4 类 `insulator/damaged/Flashover/hammer`）与 FBID 按文件名
  重叠 82.5%，按内容 md5 去重后**只有 296 张是真新增（156 张含 flashover）**。
- `nextcombo/*`、`QQ767172261/*`、`lonlonago/*` 全是「资源清单/加群赞助获取」，不是数据。
- `phd-benel/BGI` 只有 broken 类（544 张），补不了 flashover；Kaggle 无凭据；
  `sofia-loya/*`、`WhiteLiu1123/*` 只有 README。HF / Zenodo 本机网络不可达。
- GitHub release 资产直连与 `objects.githubusercontent.com` 都超时，必须走
  `gh-proxy.com` / `ghfast.top` 镜像（脚本 `.tmp_ds/dl_mirror.py`）。

**下面三组实验都只用 train 侧改动，val/test 保持 FBID 原样**，所以能和此前 4 个 run 直接比。

| 编号 | 训练数据 | 说明 |
| --- | --- | --- |
| E2 | FBID train + flashover 图 ×3（2290 条） | 只靠过采样，不引入新图 |
| E3 | MERGED train（1152 + 296 新图）+ 同上过采样 | 看同源新图是否还有边际收益 |
| E4 | 仅当 E2/E3 都无改进时 | CoordAtt 换注入位置（Backbone 各 C2f 输出）重跑消融 |

**结果（seed 0，60 epoch；E3-b32 只跑到 50 epoch 被中断，已标出）**

每格 `mAP50 / mAP50-95`；`b64` 表示 batch=64（后面为了提速补的对照）。

| 划分 | 模型 | mAP50 | mAP50-95 | normal | flashover | broken |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| val | baseline (b32) | 0.9112 | 0.5999 | 0.995/0.946 | 0.800/0.331 | 0.938/0.522 |
| val | E2 过采样 (b32) | 0.9193 | 0.5937 | 0.995/0.945 | **0.852/0.349** | 0.911/0.487 |
| val | E3 合并新图 (b32, 50ep) | 0.9118 | 0.5945 | 0.995/0.936 | 0.853/0.368 | 0.887/0.480 |
| val | baseline (b64) | **0.9234** | **0.6063** | 0.995/0.945 | 0.830/0.345 | 0.945/0.529 |
| val | E3 合并新图 (b64) | 0.9149 | 0.5911 | 0.995/0.948 | **0.853/0.354** | 0.897/0.472 |
| val | E4 CA-backbone (b64) | 0.9161 | 0.5993 | 0.995/0.935 | 0.819/0.359 | 0.934/0.504 |
| test | baseline (b32) | 0.9056 | 0.6086 | 0.995/0.961 | 0.820/0.363 | 0.902/0.502 |
| test | E2 过采样 (b32) | 0.9043 | 0.6027 | 0.995/0.959 | 0.830/0.365 | 0.888/0.483 |
| test | baseline (b64) | 0.9125 | 0.6082 | 0.995/0.956 | 0.834/0.364 | 0.908/0.505 |
| test | E3 合并新图 (b64) | **0.9199** | **0.6096** | 0.995/0.957 | **0.856/0.370** | 0.909/0.501 |
| test | E4 CA-backbone (b64) | 0.9027 | 0.6073 | 0.995/0.949 | 0.804/0.362 | 0.909/0.510 |

结论（都按同一 batch 内的对照说，不跨 batch 比较）：

1. **过采样（E2，b32）**：flashover val +5.2pt、test 只 +1.0pt，broken 掉 1–3pt，
   整体 mAP50-95 降 0.6pt。
2. **并同源新图 + 过采样（E3，b64）**：flashover **两个划分都涨**
   （val 0.830→0.853、test 0.834→0.856），test 整体 mAP50 也 +0.74pt；
   代价是 val 的 broken 掉 4.8pt（0.945→0.897），整体 val 持平。
   方向可复现：补 flashover 数据能让这个短板类稳定 +2pt 左右，但会挤占 broken。
3. **CA 换注入位置（E4，9 层 C2f/SPPF 全挂，b64）**：比同 batch baseline 低
   val 0.7pt / test 1.0pt。注意力不是这一轮的瓶颈。
4. **batch 64 比 batch 32 高 1.2pt mAP50**（0.9234 vs 0.9112），这是本轮最大的
   非模型因素；以后对照必须统一 batch，否则会把 batch 效果误读成模型改进。

**下一步建议（按性价比）**：① 若要保住 broken，把新图只用于 copy-paste 到
「无 broken 图」上、或对 broken 也做过采样，别让 flashover 独占采样权重；
② 换更大 backbone（yolov8s/m）看瓶颈是否在容量；③ 现场真实巡检图才是这
两类混淆的根治手段，公开集同源、天花板已经摸到。

**数据脚本备注**

- `scripts/make_flash_oversample.py` → `训练样本/FBID/yolo/{train_flash3x.txt,data_flash3x.yaml}`；
  txt 每行必须带 `./` 前缀（ultralytics 相对 txt 所在目录解析，否则按 cwd 找、报 corrupt image）。
- `scripts/merge_flash_subset.py` → `训练样本/MERGED/{images,labels}/{train,val,test}` + `data.yaml`；
  类别重映射 `insulator→normal、damaged→broken、Flashover→flashover、hammer→丢弃`；
  FLASH 压缩包里标签在 `labels/labels/<split>/`（双层目录）。
- 全部 run 的对照总表：`results/benchmarks/training_summary.md`（`scripts/summarize_runs.py` 生成）。


### 本轮踩到的坑（换机器/换环境要留意）

- **CA 注入丢失**（见上面第 7 条）：任何「在 YOLO 实例上改模型再 train」的写法都会失效。
- `evaluate()` 的 `model.val(workers=0)` 必须显式传：沙箱下 DataLoader 多进程命名管道被拒
  （`PermissionError: [WinError 5]` 于 `multiprocessing/connection.py::CreateFile`）。
- `train_cdcgan.py` 出图前的描述子曾按 `row.reshape(24, 8, 3)` 算，对 12288 维平铺图必崩；
  已改为 NHWC 下 8×8 块均值。


### 沙箱内对第三方库做的三处补丁（换机器要重打）
1. `ultralytics/data/dataset.py::cache_labels`：`ThreadPool(NUM_THREADS)` → 单线程 `map`。
   沙箱拒绝 multiprocessing 命名管道（`PermissionError: [WinError 5]` 于
   `multiprocessing/connection.py::CreateFile`），不改这里数据集扫描直接崩。
2. `polars==2.1.0` 是 PyPI 上的假包（纯 Python、无 `LazyFrame`），训练结束画图会报
   `name 'PyLazyFrame' is not defined`；改装 `polars 1.30.0 cp39-abi3-win_amd64`。
3. `YOLO_CONFIG_DIR=E:\创新创业\Demos\.tmp_ultra`，避开 `C:\Users\...\AppData` 写权限。

### 环境与坑（重要）

- DSH 沙箱下 `ops_bash` 不可用，命令一律走 `pwsh`。
- `pip` 在受限令牌下完全不可用（`--python` 子进程、`--target` 都会 `WinError 5`）；
  统一用 `.tmp_pip/wheel_install.py` 解 wheel（含 `cp37-abi3`/`cp39-abi3` 回退匹配）。
- **含中文的文件只用 write/edit 工具改**：PowerShell 5.1 的 `Get-Content -Raw` 按 cp936
  解码无 BOM 的 UTF-8，再 `Set-Content` 会把中文写成乱码（本次 `configs/vision.yaml`
  就被这样写坏过，`data.root` 变成 `../璁粌鏍锋湰/...`，训练报 missing path）。
- 装包时 `TEMP/TMP` 指到 `E:\创新创业\Demos\.tmp_pip`，避免写到系统临时目录被沙箱拒绝。
- `Demos` 下仍有 53 个 ACL 受限、删不掉的目录（受限令牌生成的 0700 DACL），
  普通权限删不动，需管理员终端清理：
  `.tmp_pip\` 下 39 个 `pip-*` / `tmp*`（装包残留），
  `insulator_guardian\` 下 `.pytest_basetmp`、`.pytest_tmp`、8 个 `pytest-cache-files-*`、5 个 `tmp*`。
  管理员 PowerShell 里：
  `Remove-Item "E:\创新创业\Demos\.tmp_pip","E:\创新创业\Demos\insulator_guardian\.pytest_basetmp","E:\创新创业\Demos\insulator_guardian\.pytest_tmp" -Recurse -Force -ErrorAction SilentlyContinue`
  其余零散目录按通配删：
  `Get-ChildItem "E:\创新创业\Demos\insulator_guardian" -Filter "pytest-cache-files-*" -Force | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue`、
  `Get-ChildItem "E:\创新创业\Demos\insulator_guardian" -Filter "tmp*" -Force | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue`
- `.venv` 是训练环境，不要删；`data/` 仍为空（FBID 在 `训练样本/`，不进 git）。

## broken 算法验证（batch 档位 × CA 注入位置）

**为什么换 broken**：flashover 与污秽在图像上本就混淆、标注也不稳；broken 是结构破损，
标注可信，适合当「算法有没有用」的验证目标。数据仍是 FBID 1152 张训练 / 128 val / 320 test。

**实验矩阵**（全部 yolov8n、60 epoch、seed 0、`--cache ram`、`--no-ca` 为基线）：

| batch | baseline | CA@SPPF | CA@backbone（9 层） |
| ---: | --- | --- | --- |
| 32 | 0.9380/0.5223 ｜ 0.9015/0.5018 | 0.9525/0.5314 ｜ 0.9013/0.4928 | 0.9408/0.5519 ｜ 0.9050/0.5108 |
| 64 | 0.9446/0.5285 ｜ 0.9081/0.5048 | 0.9440/0.5044 ｜ 0.9048/0.5014 | 0.9343/0.5038 ｜ 0.9087/0.5104 |
| 96 | 0.9514/0.5233 ｜ 0.9095/0.5021 | —（未跑） | 0.9167/0.4988 ｜ 0.9024/0.4808 |

每格 `val ｜ test`，数值是 broken 单类的 `mAP50/mAP50-95`。原始 JSON：
`results/benchmarks/vision_eval_*_{val,test}.json`，汇总表 `results/benchmarks/broken_summary.md`（`summarize_runs.py --focus broken`）。

**结论（按证据强度排）**：

1. **CA 注入位置在 broken 上没有可复现增益。** b32 上 backbone 的 mAP50-95 比 baseline 高
   3.0pt（val），到 b64 变 −2.5pt、b96 变 −2.4pt；同 batch 内三档 mAP50 差距 ≤1.5pt，
   而 seed 间波动 0.9–2.1pt、batch 间 0.7–1.2pt —— 这点差距落在噪声里。
2. **batch 不是越大越好。** baseline 的 broken mAP50 随 batch 上升（0.9380→0.9446→0.9514），
   但 test 几乎不动（0.9015→0.9081→0.9095），整体 mAP50-95 以 b64 最好；batch 96 的价值
   在吞吐（17–19 s/epoch、显存 11.9 GB、GPU 利用率 65%），不在精度。
3. **broken 的实际水平**：mAP50 稳定在 0.90–0.95、mAP50-95 0.50–0.55；test 比 val 低
   0.5–1.5pt（test 只有 192 个 broken 框，抖动大）。

**口径**：CA 只能当「结构选项」，不能写成「提升 mAP 的模块」；本数据上决定精度的是
数据质量与 seed/batch 噪声，不是注意力注入位置。

**要往下走还需要**：① 每档 ≥3 个 seed，用均值±极差才能谈 ±1pt 的差别；② imgsz 960
（broken 目标小，分辨率是最有物理依据的杠杆，单轮 40–50 min）；③ conf 阈值扫描
（`scripts/sweep_broken_conf.py` 已写好未跑）；④ 换 yolov8s/m 探容量边界。

## 困难场景增广（S1/S2/S3）与 RFA 对照（2026-10-30）

**动机**：真实巡检会遇到起雾、抖动、离焦、暗光与雨痕。先不改结构，只在训练集上做
退化模拟，看数据侧还能挤出多少精度。

**构造**（`scripts/make_degraded.py`，产物 `训练样本/DEG/`）：
- 退化算子：雾（大气散射模型）、运动模糊、离焦模糊、低照度+噪声、雨痕；每张随机 1–2 种，
  severity ∈ {1,2,3}，最长边压到 1280。
- 训练集三套：**S1** 原始 FBID 1152；**S2** 仅退化 1152；**S3** 原始+退化混合 2304。
- 测试两套：**干净** = FBID test 320；**困难** = 同 320 张的退化版 `test_deg`。
- 全部 60 epoch、batch 64、`--cache ram`、seed 0，唯一变量是训练集；RFA 用原始数据。

| 训练集 | 测试 | normal P/R | flashover P/R | broken P/R | mAP50 | mAP50-95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| S1 原始 | 干净 | .996/.997 | .913/.730 | .941/.859 | 0.911 | 0.603 |
| S1 原始 | 困难 | .992/.903 | .697/.621 | .862/.620 | 0.751 | 0.482 |
| S2 仅困难 | 干净 | .998/.997 | .870/.686 | .862/.880 | 0.881 | 0.577 |
| S2 仅困难 | 困难 | .992/.994 | .829/.650 | .840/.819 | 0.846 | 0.550 |
| **S3 混合** | **干净** | .997/.999 | .896/.787 | .929/.880 | **0.914** | **0.605** |
| **S3 混合** | **困难** | .989/.991 | .861/.707 | .927/.849 | **0.887** | **0.577** |
| RFA（原始） | 干净 | .995/.997 | .880/.734 | .946/.901 | 0.913 | 0.604 |
| RFA（原始） | 困难 | .993/.920 | .840/.581 | .932/.625 | 0.769 | 0.492 |

**结论**：
1. **混合增广（S3）是唯一「干净不掉、困难大涨」的方案**：干净 +0.3pt，困难 +13.6pt
   （broken 0.690→0.883、flashover 0.631→0.784），困难集召回提升（broken .620→.849）
   比精度更明显。
2. **只用退化图（S2）会牺牲干净集**：困难 +9.5pt，但干净 flashover −6.3pt；适合「现场必然
   恶劣」的场景，不适合通用部署。
3. **RFA 单独用几乎不动**：干净 +0.2pt、困难 +1.8pt，都在噪声量级；只有干净 broken
   mAP50 0.904→0.926 稍像样。
4. 排序：干净集 **S3 ≈ RFA ≈ S1 > S2**；困难集 **S3 > S2 > RFA ≈ S1**。数据侧收益（+13.6pt）
   比结构侧（<2pt）高一个数量级，这是本轮最明确的结论。
5. 口径：单 seed；困难测试集是生成的，只代表一种退化分布，不代表真实雾天/雨天。

**下一轮最值得做**：S3 训练集 + RFA（数据+结构两条线同时上），再 3 seed 确认；
以及 `sweep_broken_conf.py` 看困难集 F1 拐点。

**产物**：`results/benchmarks/pr_table_2026-10-30.md`；权重 `results/runs/{real_deg_v8n,
real_degmix_v8n,real_rfa_v8n}/weights/best.pt`。

## 2026-10-31 01:50 · 实验矩阵中断记录（未完成，明日续跑）

用户 01:47 主动停掉训练链，前 7 个 run 已全部 exit=0，第 8 个（real_baseline_b32_960）
跑到约 21 epoch 被终止，半成品目录已删除。

| # | run | 数据 | batch | imgsz | seed | 状态 | 用时 |
|---|-----|------|-------|-------|------|------|------|
| 1 | real_degmix_rfa_v8n | S3 + RFA | 64 | 640 | 0 | 完成 | 28.2 min |
| 2 | real_baseline_b64_s1 | S1 | 64 | 640 | 1 | 完成 | 15.3 min |
| 3 | real_baseline_b64_s2 | S1 | 64 | 640 | 2 | 完成 | 14.5 min |
| 4 | real_deg_b64_s1 | S2 | 64 | 640 | 1 | 完成 | 15.8 min |
| 5 | real_deg_b64_s2 | S2 | 64 | 640 | 2 | 完成 | 17.4 min |
| 6 | real_degmix_b64_s1 | S3 | 64 | 640 | 1 | 完成 | 31.7 min |
| 7 | real_degmix_b64_s2 | S3 | 64 | 640 | 2 | 完成 | 31.8 min |
| 8 | real_baseline_b32_960 | S1 | 32 | 960 | 0 | **未完成** | — |
| 9 | real_degmix_b32_960 | S3 | 32 | 960 | 0 | **未跑** | — |

**续跑命令**（矩阵驱动 `E:/创新创业/Demos/.tmp_run/run_matrix.py`，把 RUNS 里前 7 项删掉即可）：
```powershell
cd E:\创新创业\Demos
.\.venv\Scripts\python.exe .tmp_run\run_matrix.py
```

**评测命令**（7 个已完成 run 的干净/困难双测试集，约 15 分钟）：
```powershell
cd E:\创新创业\Demos\insulator_guardian
..\.venv\Scripts\python.exe scripts\eval_pr_table.py --device 0 `
  --weights "S1 原始=..\results\runs\real_baseline_b64_v8n\weights\best.pt" `
  --weights "S1 seed1=..\results\runs\real_baseline_b64_s1\weights\best.pt" `
  --weights "S1 seed2=..\results\runs\real_baseline_b64_s2\weights\best.pt" `
  --weights "S2 seed1=..\results\runs\real_deg_b64_s1\weights\best.pt" `
  --weights "S2 seed2=..\results\runs\real_deg_b64_s2\weights\best.pt" `
  --weights "S3 seed1=..\results\runs\real_degmix_b64_s1\weights\best.pt" `
  --weights "S3 seed2=..\results\runs\real_degmix_b64_s2\weights\best.pt" `
  --weights "S3+RFA=..\results\runs\real_degmix_rfa_v8n\weights\best.pt" `
  --test "干净=..\训练样本\FBID\yolo\data.yaml" `
  --test "困难=..\训练样本\DEG\data_s1_testdeg.yaml"
```
产物写 `results/benchmarks/pr_table_<date>.md`，之后据此更新 WORKLOG 与报告第 4 节。

## 2026-10-31 14:30 · 七组权重 × 双测试集逐类 P/R（seed 汇总）

数据源：`results/benchmarks/pr_table_2026-10-31.md`（8 组权重 × 2 测试集 × 3 类）。
S1 = 原始 FBID 1152；S2 = 仅人工退化 1152；S3 = 原始 + 退化 2304。
"全体" 为 mAP50 / mAP50-95；逐类为 mAP50。S1 为 3 seed（s0/s1/s2），S2/S3 为 2 seed，S3+RFA 单 seed。

| 训练集 | 干净·全体 | 困难·全体 | 干净·broken | 困难·broken | 干净·flashover | 困难·flashover |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S1（3 seed 均值） | 0.910 / 0.603 | 0.746 / 0.480 | 0.902 | 0.674 | 0.832 | 0.625 |
| S2（2 seed 均值） | 0.890 / 0.581 | 0.865 / 0.557 | 0.899 | 0.868 | 0.775 | 0.732 |
| S3（2 seed 均值） | **0.922 / 0.606** | **0.887 / 0.579** | **0.927** | **0.897** | **0.844** | **0.770** |
| S3 + RFA（单 seed） | 0.913 / 0.602 | 0.890 / 0.582 | 0.922 | 0.904 | 0.821 | 0.770 |

**结论（seed 化之后，与单 seed 时的判断有修正）**

1. **S3 混合增广是两个测试集同时变好**：干净集 mAP50 +1.2pt（0.910→0.922）、困难集 +14.1pt
   （0.746→0.887）；broken 干净 +2.5pt、困难 +22.3pt。上一轮单 seed 看到的「S3 干净集 −3pt」
   是 seed 噪声（S1 三个 seed 自己就跨 0.904~0.915）。
2. **S2 是「拿干净集换困难集」**：干净集 −2.0pt、flashover −5.7pt，困难集 +11.9pt。
   如果部署场景确定是恶劣天气，S2 可用；否则 S3 更稳。
3. **RFA 叠在 S3 上没有增益**：相对 S3 均值，干净 −0.9pt、困难 +0.4pt、broken −0.5 / +0.8pt，
   全部在 seed 极差（0.9~2.2pt）以内。RFA 无增益这个结论在 3 种数据配方上都成立。
4. **flashover 依然是最弱类**：干净 0.83~0.84、困难仅 0.63~0.77；broken 反而在增广后接近饱和
   （干净 0.93、困难 0.90）。报告里把 broken 当主指标，flashover 降为附录是对的。

**这一轮真正的结论句**：在这个数据与预算下，能稳定拿到的增益来自**数据侧混合增广**（干净 +1.2 /
困难 +14.1 / broken-困难 +22.3），结构侧（CA、RFA）在 seed 噪声内测不出；这条比之前"数据侧远大于
结构侧"的说法更精确——混合增广不仅不掉干净集，还能小幅提升。

## 2026-10-31 16:10 · imgsz 960 两档补齐 + 完整矩阵

| 配方 | 训练分辨率 | 干净·全体 | 困难·全体 | 干净 broken | 困难 broken | 用时 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| S1（3 seed 均值） | 640 | 0.910 / 0.603 | 0.746 / 0.480 | 0.902 | 0.674 | 15 min |
| S2（2 seed 均值） | 640 | 0.890 / 0.581 | 0.865 / 0.557 | 0.899 | 0.868 | 16 min |
| S3（2 seed 均值） | 640 | 0.922 / 0.606 | 0.887 / 0.579 | 0.927 | 0.897 | 32 min |
| S3 + RFA | 640 | 0.913 / 0.602 | 0.890 / 0.582 | 0.922 | 0.904 | 28 min |
| S1 960 | 960 | **0.938 / 0.630** | 0.706 / 0.452 | **0.932** | 0.632 | 35.5 min |
| S3 960 | 960 | 0.936 / 0.619 | **0.892 / 0.575** | 0.916 | 0.871 | 52 min |

（640 的行在 640 下评测，960 的行在 960 下评测；均为 test 320 张，`pr_table_2026-10-31.md`
与 `pr960/pr_table_2026-10-31.md`。）

**结论**

1. **分辨率只在清晰图上换精度**：S1 从 640→960，干净集 +2.8pt（0.910→0.938）、
   broken +3.0pt；但困难集 −4.0pt（0.746→0.706）、broken −4.2pt。S3 也是同样趋势
   （干净 +1.4、困难 +0.5，基本持平）。原因是人工退化（雾/模糊）本身压掉了高频细节，
   高分辨率的优势在输入侧就被抹平，还额外放大了训练/测试分布差。
2. **两个条件都稳的只有 S3 混合增广**：640 下干净 +1.2 / 困难 +14.1；960 下与 S1-960
   打平（0.936 vs 0.938 干净、0.892 vs 0.706 困难）。要一个"全天候"配置，选 S3@640 或 S3@960。
3. **单目标最优**：干净/晴天用 S1@960（0.938，broken 0.932）；恶劣天气用 S3@640
   （困难 0.887、broken 0.897）；两者差 19pt 的困难集差距说明部署时必须按场景选型。
4. RFA 仍然无增益（三种配方都验证过）；flashover 依旧最弱。

**这一轮的完整结论句**：算法侧（CA / RFA / 分辨率）在本数据上都不构成稳定增益，
唯一在两个测试条件下都提升的是**数据侧混合增广**；分辨率是"晴天专用"的开关。

---

## 2026-11-02 21:50 参考资料与跨数据集对照

**参考项目（GitHub 检索，2026-11-02）**：`Deepleen/CACS-YOLO`(21★, AGPL-3.0)、`zhangzhengde0225/FINet`(144★, 无 LICENSE)、`LuYang-2023/Insulator-Defect-Detection-YOLO`(34★, MIT)，均无 release 权重。笔记 `Demos/docs/参考项目对照_CACS-YOLO_FINet.md`。
- CACS-YOLO：backbone 每个 stage 的 C2f 换成 `CACS_C2f`，`CACS_Bottleneck` 把通道对半切后对分支加 `CoordAttlayer`，cat 后 `channel_shuffle`——与我们「整层包 CoordAttWrapper」是不同挂法。
- FINet：径向雾公式（见 `--fog radial`），另主张 13,700 张雾天数据。

**SFID 不可达**：`ihepbox.ihep.ac.cn` https 握手 `SSL: UNEXPECTED_EOF_WHILE_READING`、http 502，40 次重试全败；百度网盘/Google Drive 在本环境不可用。

**改用 HF 镜像（hf-mirror.com）**：
- `KeenForgeAI/CPLID_Insulators-corrected`（72 MB，VOC）→ `训练样本/CPLID/yolo`：143 图 / 286 框（normal 239、broken 47，1152×864）。仓库只上传了 143 张图，845 个 xml 里多数找不到图。
- `introvoyz043/InsulatorDataSet`（213 MB，CPLID 原版）→ `训练样本/IDD/yolo`：248 图 / 248 框，框是**缺陷局部**。

**跨数据集（不微调）**：S3@640 / S1@960 在 CPLID 上 mAP50 0.147 / 0.086（broken 均为 0），在 IDD 上均为 0.000。原因不是单纯过拟合：标注层级不同（整串 vs 缺陷局部）+ 拍摄域差异，跨集数字必须在统一标注口径后才可比。产物 `results/benchmarks/pr_table_2026-11-02.md`。

**代码**：`scripts/make_degraded.py` 新增 `--fog {depth,radial,both}`，默认 depth（旧数据不变）。

## 2026-11-02 22:40 纯算法验证：误差传播 + 跨集口径

**① 跨集口径对齐（CPLID）**：把 defect 局部框换回 insulator 整串框后重评，S3@640 mAP50 0.125、S1@960 0.099，broken 仍为 0.000 → 说明上一轮的低分**主要来自域差异（拍摄距离/尺度），不是标注口径**。产物 `results/benchmarks/pr_table_2026-11-02.md`，重建脚本 `Demos/.tmp_ds/cplid_string.py`（143 图 / 239 框 / 47 张缺陷图）。

**② 视觉误差传播（新增 `scripts/sim_noise.py`）**：按实测 P/R 给仿真检测器注入漏检/误检，跑 5 档对照（产物 `results/noise/noise_20261102.{json,md}`）：
- 15% 漏检：无影响（789 步 / 7 任务 / 0 碰撞）——多帧冗余 + 缺陷点去重把漏检吃掉了。
- 15% 误检：任务涨到 44 个、3000 步不收敛、巡检任务被饿死。
- 30% 误检：48 个任务 + 11 次碰撞。
- 结论：决策闭环的短板是**误检抑制**，不是召回；后续要加置信度门限、K 帧确认、队列上限。


## 2026-11-02 22:50 ⑧ 加固：K 帧确认 + 置信度门限（实测）

把上一节建议的两条加固真正实现并复测：

**实现**
- `src/decision/scheduler.py`：`SchedulerConfig.confirm_frames`（默认 1=旧行为）；`InspectionScheduler._candidates` 按 `dedupe_radius` 就近归并候选缺陷点，同一缺陷要在 K 个**不同帧**里被看到才建复检任务；`stats["pending_confirm"]` 记录被压住的候选；`clear()/reset()` 一并清空。
- `scripts/sim_noise.py`：`--confirm-frames`（默认 1/2/3 三档）、`--conf-threshold`（覆盖调度器缺陷置信度门限）；仿真误检的置信度改成 `U(0.50, 0.90)`，门限才有意义。

**K 帧确认（`results/noise/noise_20261102.md`，12 组，单 seed）**
| K | 15% 误检：创建/幽灵/完成 | 30% 误检：创建/幽灵/完成 |
| ---: | ---: | ---: |
| 1 | 40 / 37 / 6 | 46 / 43 / 7 |
| 2 | 36 / 33 / 13 | 45 / 42 / 14 |
| 3 | 36 / 33 / 19 | 38 / 35 / 19 |

**置信度门限（`results/noise/threshold/noise_20261102.md`）**
- 门限 0.85 + K=2 + 15% 误检：只建 1 个任务、643 步收工、0 幽灵，但**3 个真缺陷只复检到 1 个**。
- 门限 0.70 基本不改变幽灵数量（32–40 个），因为仿真的误检置信度就落在 0.5–0.9 区间中部。

**结论（要如实写）**
- K 帧确认把幽灵任务压掉 10–25%、30% 误检下碰撞从 11 次降到 0，但**没有一次能把 3000 步收敛回 789 步**：每帧独立同分布的误检会在机器人移动过程中不断"刷新"新幽灵点，任务队列被灌满，巡检任务饿死。
- 置信度门限能清空幽灵，但真缺陷的置信度也在 0.6–0.9，门限一抬就一起杀掉——**单靠决策侧的启发式换不来收敛**，瓶颈在检测端精度（P≈0.86）。
- 因此 ⑧ 的结论从"要加门限和 K 帧确认"修正为：**误检必须在检测端抑制**（更高 P、更强 NMS、多帧跟踪由检测器输出轨迹而不是调度器猜），决策侧只保留 K 帧确认作为廉价的减噪手段（K=2 是性价比点：幽灵 -11%，真缺陷几乎不丢）。

## 2026-11-02 22:50 ⑥ 切片推理对照（`scripts/tiled_eval.py`）

> ⚠️ 下面的数字作废：当时 `iou_matrix` / `match_ids` 把类别列当成 cx 用了（列切片写成 `[..., 0:4]`，而输入是 `[cls, cx, cy, w, h, conf]`），匹配本身就是错的。修正见下一节。

整图 640 vs 2×2 切片 640（overlap 0.2，切片内推理后类内 NMS 合并），在 FBID test 前 40 张上量 recall@0.5：

| 类别 | 整图 | 2×2 切片 |
| --- | ---: | ---: |
| 全体 | 84.5% | 77.5% |
| normal | 100.0% | 77.5% |
| flashover | 71.2% | 77.3% |
| broken | 95.7% | 78.3% |

- 切片只帮了 flashover（+6.1pt），把 normal 拉垮（−22.5pt）：绝缘子串跨切片被切断，两半各匹配不上 GT。
- 说明朴素的等分切片不可用；要做就得配 SAHI 那套「片段合并（NMM）+ 重叠 0.3–0.4 + 长条目标不切」。产物 `results/benchmarks/tiled_eval.json`。

## 2026-11-02 23:10 ⑥' 切片修正：IoU 列错位修复 + NMM（SAHI 式合并）

### 先修了一个会污染结论的 bug
`scripts/tiled_eval.py` 里 `iou_matrix(a, b)` 直接把入参当 `cxcywh`，但调用方传的是 `[cls, cx, cy, w, h, conf]` —— 等于拿**类别号当 cx** 在算 IoU，`match_ids` 也是同一份代码。上一节 84.5% → 77.5% 那组数字因此无效，已在原处标注作废。

修法：`iou_matrix` 内部按列数分派，`>=5` 列取 `[1:5]` 作几何，其余原样。修完的语义自检：同一个框自匹配 IoU = 1.0；两个各占一半的切片框会被 `nmm` 并成外接框。

### NMM 实现
按类贪心：取 conf 最高的框当种子，与其余框算 IoU 与 IoM（交集 / 较小框面积），`IoU ≥ 0.2` 或 `IoM ≥ 0.35` 的并成一个外接框，置信度取组内最大。阈值是按切片重叠率 0.35 反推的：两片切开的同一根绝缘子，重叠率约 0.3，对应 IoU ≈ 0.2。

### 结果一：域内（FBID test，120 张，640）

| 类别 | 整图 | 2×2 + NMS | 2×2 + NMM | GT |
| --- | ---: | ---: | ---: | ---: |
| 全体 | 88.24% | 89.46% | 89.46% | 408 |
| normal | 100.0% | 98.5% | 99.2% | 132 |
| flashover | 77.8% | 82.8% | 82.3% | 203 |
| broken | 95.9% | 91.8% | 91.8% | 73 |

NMM 与 NMS 在这批图上打平：FBID 的图里绝缘子只占画面一小块，2×2 切开后很少出现「目标跨切片」，合并策略就无从发力。

### 结果二：跨域整串（CPLID string，143 张，640）—— 这里才见真章

| 类别 | 整图 | 2×2 + NMS | 2×2 + NMM | GT |
| --- | ---: | ---: | ---: | ---: |
| 全体 | 24.27% | 28.87% | **38.91%** | 234 |
| normal | 30.2% | 35.9% | **48.4%** | 192 |
| broken | 0.0% | 0.0% | 0.0% | 47 |

CPLID 是「一根绝缘子串横跨整幅图」，切片把整串切碎，NMS 只能留下其中一段（28.9%），NMM 能把几段拼回整串（38.9%，+14.6pt 相对整图）。broken 三档都是 0：模型在这个域上根本认不出破损，不是合并的问题。

### 结论
- 切片推理的收益与「目标是否跨越切片边界」强相关，不是普适增益；域内单目标场景不必上切片。
- NMM 的实现前提是**先修好 IoU 的列语义**——这次差点用一个错误指标得出「NMM 没用」。
- 跨域整串场景仍只有 39% recall，切片只算止血，不解决域差。

产物：`results/benchmarks/tiled_eval_2x2_ov35.json`、`results/benchmarks/cplid_string/tiled_eval_2x2_ov35.json`。

## 2026-11-02 23:20 三项收尾：容量阶梯 / conf 扫描 / 标定鲁棒性

### ④ 容量阶梯：yolov8s 没有换来精度
S3 配方（2304 张、60 epoch、batch 48）把 yolov8n 换成 yolov8s（`results/runs/real_s3_yolov8s/weights/best.pt`）：

| 配方 | 干净集 mAP50 / 95 | 困难集 mAP50 / 95 | broken 干净 / 困难 |
| --- | --- | --- | --- |
| S3 + yolov8n（2 seed 均值） | 0.922 / 0.606 | 0.887 / 0.579 | 0.927 / 0.897 |
| S3 + yolov8s（1 seed） | 0.911 / 0.612 | 0.888 / 0.586 | 0.927 / 0.925 |

干净集 −1.1pt、困难集 +0.1pt，只有 mAP50-95 涨 0.6–0.7pt。**2304 张图撑不起更大容量**，模型侧的「换大模型」这条路在本数据规模上无效。

### conf 扫描：F1 是平台，不是峰
`scripts/sweep_broken_conf.py`，S3 权重在困难测试集上扫 0.05–0.95：

- 0.05–0.45 几乎一条平台，F1 0.895–0.899（最优点 0.30：P 0.962 / R 0.844 / F1 0.899）；
- 0.55 起塌陷，0.85 时 recall 只剩 0.031。
- 结论：部署门限留 0.25–0.30，抬门限只换漏检。也说明 ⑧ 仿真里的 15–30% 误检是压力测试，实测 broken 的 P 已到 0.95。

产物 `results/benchmarks/conf_sweep_real_degmix_b64_s1_test.{json,md}`。

### ⑨ 标定鲁棒性：几何先定死一条带
新增 `scripts/calib_robust.py`（全 numpy 向量化，19k 条射线 3 秒），`CameraModel` 增加 `roll_deg`（默认 0）。产物 `results/calibration/calib_robust_20261102.{json,md,png}`。

**几何本身**：挂高 1.5 m + 俯仰 25° 时地板可见带只有 **1.19–3.99 m**（光轴落点 3.22 m）。仿真里 `max_range_m = 6` 有一半用不上——4 m 外的检测框投不到地面，拿不到世界坐标，调度器会直接丢掉。

**扰动敏感度（全体 p95 / 远端 3.3–4.0 m）**

| 扰动 | 全体 p95 | 远端 p95 |
| --- | ---: | ---: |
| 俯仰 +1° | 0.14 m | 0.16 m |
| 俯仰 +2° | 0.26 m | 0.30 m |
| 挂高 +10 cm | 0.22 m | 0.26 m |
| 横滚 +3° | 0.21 m | 0.32 m |
| fx +2% | 0.03 m | 0.04 m |
| 检测框中心 +5 px | 0.04 m | 0.04 m |
| 组合（俯仰 +2°、挂高 +0.1、横滚 +1°） | 0.09 m | 0.16 m |

工程含义：规划层 `goal_tolerance = 0.15 m` ⇒ **俯仰标定要 ≤1°、挂高误差要 ≤5 cm**。俯仰偏差与挂高偏差方向相反时会互相抵消（组合档只有 0.09 m），所以实测标定不能只校准一个量。

## 2026-11-02 23:15 阶段收尾：当前状态与下一步

### 已提交
- `ad6af2e` K 帧确认 + 置信度门限对照、切片推理召回对照、`train_vision --model`
- `5bdcaa3` 修正 IoU 列错位 + NMM 合并、误差传播 / 容量阶梯 / conf 扫描 / 标定鲁棒性五组验证、11-02 版报告与三处文档
- 远端 `main = 5bdcaa3`，工作区干净；`pytest` 82 passed / 5 skipped
- 顺手修好 `.gitignore`：之前的中文规则是 cp936 乱码，`训练样本/`、`创新创业课/`、`国创/` 实际没被排除；已重写为 UTF-8 并补 `*.pt` / `*.onnx` / `*.engine`

### 本轮结论（一句话版）
1. 识别：算法侧（CA / RFA / 分辨率 / 容量）都比不出可复现增益；数据侧混合增广（S3）是唯一双条件都升的配方。
2. 闭环：对漏检不敏感（15% 漏检步数不变），对误检极敏感（15% 误检不收敛）；决策侧 K 帧确认只能减噪。
3. 几何：可视带只有 1.19–3.99 m；0.15 m 容差反推要求俯仰 ≤1°、挂高 ≤5 cm。
4. 切片：只在「目标跨切片」时有收益（跨域整串 NMM 38.9% vs 整图 24.3%）；域内打平。
5. 跨域：CPLID / IDD 的 mAP50 只有 0.099–0.125 与 0.000，域差异是硬墙。

### 下一步（已与用户确认排序）
| # | 任务 | 时长 | 状态 |
| ---: | --- | --- | --- |
| 1 | 提交 + 推送 | 10 min | ✅ 完成（5bdcaa3） |
| 2 | 两级检测（先检绝缘子 → ROI 内判缺陷） | 2–3 h | 待定设计：ROI 内「分类」还是「再检测」 |
| 3 | 多 seed 补齐（960 两档、S3+RFA 各补 2 seed） | 3–4 h | 排队 |
| 4 | 检测端误检抑制（更强 NMS / 跨帧轨迹 / 难负样本） | 3 h+ | 排队 |
| 5 | 真机或半实物验证 | — | 缺硬件 |

### #2 的待决问题
调度器需要**缺陷点坐标**才能规划复检机位，只做 ROI 分类给不出坐标；所以倾向「ROI 内再检测」。
但第二级要单独训一个小模型、且两级的召回会相乘（级联漏检），需要先确认：
- 第一级只输出 insulator 框（不分类缺陷），第二级在裁图里做三分类检测；
- 第一级阈值可以放低（宁多勿漏），第二级用 NMS + conf 0.25–0.30（依据 conf 扫描）。

### 环境提醒（省得下次重新踩）
- `..\.venv\Scripts\python.exe` 是训练/评测解释器；pytest 用 conda python（venv 里没装 pytest）。
- 沙箱下 DataLoader 只能 `workers=0`；并行训练更慢，串行 + 大 batch（96）才是吞吐上限。
- 跑 ultralytics 要设 `YOLO_CONFIG_DIR=E:\创新创业\Demos\.tmp_ultra`，画图要设 `MPLCONFIGDIR`。
- 报告编译：`xelatex` 跑两遍，`TEXMFVAR/TEXMFCACHE/TMP` 指到 `report2Stu\.tmp`。

## 2026-11-02 23:40 #2 两级检测：先否决了方案，再用数据确认

### 先撞上的标注事实
- 写 `scripts/make_two_stage_data.py` 统计后立刻发现：FBID 的缺陷图**没有「整串」框**。
  train 里 class 2（insulator）只出现在 578 张正常图上（823 个框），缺陷图只标了缺陷区域。
- 也就是说「先检整串 → 裁出来再分类」这条常规两级路线，在现有标注上根本拿不到带缺陷的裁图
  （`crops_without_defect = 823 / 823`）。要么换有整串标注的数据集，要么改用缺陷框做上下文裁图。

### 于是改测更根本的问题：裁图/放大到底有没有用
脚本 `scripts/roi_upscale_probe.py`（批量推理，699 个 GT 缺陷框，S3 权重 `real_degmix_b64_s1`，imgsz 640）：

| 输入形式 | flashover 召回@0.25 | broken 召回@0.25 | 平均置信度（f / b） |
| --- | ---: | ---: | --- |
| 整图（基线） | **0.339** | **0.844** | 0.233 / 0.606 |
| 紧裁 + 放大 2×（典型两级做法） | 0.000 | 0.000 | 0.000 / 0.000 |
| 松裁 3× 框宽 | 0.002 | 0.042 | 0.001 / 0.021 |
| 很松裁 5× 框宽 | 0.221 | 0.583 | 0.144 / 0.382 |

### 结论
1. **两级检测在本检测器上不成立**：裁掉上下文后，同类置信度中位数直接掉到 0，连松裁 5 倍框宽
   （基本保留了整串）都恢复不到整图水平——模型依赖的是「整幅图里的绝对尺度与上下文」，
   不是「局部像素够不够」。这与 imgsz 960 无收益、切片只在跨域整串上有用的结论是同一件事。
2. 裁图还会改变预测框的形状（大串被切成小框、相邻缺陷被合并），按 IoU≥0.5 的逐框召回进一步失真。
3. 因此 #2 不做两级检测；如果以后要试，前提是换一个有整串标注的数据集，并且第二级用
   「整串级 ROI + 与训练一致的尺度先验」而不是紧裁。

### 产物
- `Demos/results/benchmarks/roi_probe.json`
- `Demos/insulator_guardian/scripts/roi_upscale_probe.py`（三分支裁法对比，批量推理，1 分钟左右跑完）
- `Demos/insulator_guardian/scripts/make_two_stage_data.py`（保留作为标注事实的证据）

## 2026-11-02 23:50 今日收尾（明天从这里继续）

### 状态
- 本地提交：`5476047`（两级检测证伪 + WORKLOG）、`7b7a3ca`（23:15 阶段收尾）、`5bdcaa3`（已推送，远端 main = 5bdcaa3）
- **本地领先远端 2 个提交**，`git push` 因 `Recv failure: Connection was reset`（github.com:443 不通）失败，明天先重试
- 工作区干净；`pytest` 82 passed / 5 skipped

### 明天第一件事：补推送
```powershell
cd E:\创新创业
git push origin main            # 若仍失败，隔几分钟重试，或先 git log 确认本地状态
git ls-remote origin refs/heads/main   # 期望与 git rev-parse HEAD 一致
```

### 然后按这个顺序做
| # | 任务 | 时长 | 起点 |
| ---: | --- | --- | --- |
| 1 | 多 seed 补齐（960 两档、S3+RFA 各 +2 seed） | 3–4 h | `.tmp_run/run_matrix_960.py` 照着改成 seed 循环；每个 run 约 35 / 52 分钟 |
| 2 | 检测端误检抑制（难负样本 + 跨帧轨迹一致性） | 3 h+ | 证据在 `results/noise/`，方向见 23:15 节的第 4 条 |

### 多 seed 的预期产出
- 现在的结论里，标注「单 seed」的格子有：`S1@960`、`S3@960`、`S3+RFA`。
- 补完可以给出三档的 seed 均值 ± 极差，报告 §4.5 表 8 与 §5 结论 (2) 再改一次口径。

### 不再做的事
- 两级检测（裁图/ROI）：已用 699 个 GT 框证伪，见上一节；除非换成有整串标注的数据集，否则不碰。

## 2026-12-01 方向 #1：调度端抗误检（滑动窗确认 + 视锥 Log-Odds 消警 + 隔离冷却 + 防饥饿）

### 动机（P1：闭环在 15%–30% 误检下不收敛）
- 旧实现 `_candidates` 跨全周期累加（`W=∞`），3000 步内 ~60 个 1 m 格子必然因生日悖论被同一格命中 ≥K 次 → 幽灵复检源源不断，常规巡检被饿死。
- 相机地面可视带 `[1.19, 3.99] m` 恰好覆盖复检距离 `[1.5, 3.75] m`，接近途中目标点必然进入无遮挡视锥，可用「看得见却没检出」做负观测。
- 调度器机位按 `robot_radius=0.3` 膨胀、Planner 按 `0.3+0.1` 膨胀，不一致导致机位落在禁行带 → 擦柱碰撞。

### 改动（新功能默认关闭，基线行为不变）
- `configs/decision.yaml` / `src/decision/scheduler.py`：`confirm_window` 滑动窗、`use_belief` + `belief_*` Log-Odds 信念、视锥负观测（`line_clear_world` 判遮挡）主动核销幽灵任务、`quarantine_frames` 同位置冷却、`max_consecutive_defects` 防饥饿配额；视线判定改用原始地图，机位可通行用膨胀地图。
- `src/integration/pipeline.py`：`scheduler.set_map(planner.planning_map)` 对齐膨胀；`_point_in_fov` 回调；`task_cancelled` 台账事件；`ledger_path=None` 真正关闭落盘。
- `scripts/sim_noise.py`：新增 `burst`（视锥内 3 连帧驻留误检）模式与 `--ablation`（S0–S4 × 5 seeds × 5 工况）。
- `tests/test_scheduler.py`：+5 条单测（滑动窗过期、视锥核销、遮挡不核销、防饥饿、隔离冷却）。`pytest` 91 passed / 1 skipped；`demo_pipeline.py` 无噪声 7/7 任务、0 碰撞、910 步。

### 结果（5 seeds `[7..11]`，上限 3000 步；碰撞为 5 seeds 求和）
完整表：`results/noise/noise_ablation_20261201.md`，图：`results/plots/noise_ablation_20261201.png`。

| 工况 | S0 K=1 | S2 K=3,W=∞ | S3 K=3,W=10 | S4 S3+Belief+Q=2 |
| --- | --- | --- | --- | --- |
| 无噪声 | 100% / 934 步 / 0 碰 | — | — | 100% / 923 步 / 0 碰 |
| iid 15% | 0% / 0 碰 | 0% / 3 碰 | **100% / 896 步 / 0 碰** | 100% / 932 步 / 0 碰 |
| iid 30% | 0% / 9 碰 | 0% / 5 碰 | 100% / 1448±362 步 / 2 碰 | **100% / 1297±305 步 / 0 碰** |
| burst 15% | 0% / 42 碰 | 0% / 26 碰 | 0% / 26 碰 | **80%** / 2731±293 步 / **49 碰** |
| burst 30% | 0% / 5 碰 | 0% / 0 碰 | 0% / 0 碰 | 0%（巡检 2.6/4，真缺陷 2.8/3）/ 0 碰 |

### 口径（如实）
- **i.i.d. 误检已解决**：主要贡献来自滑动窗（S3），Log-Odds 消警在 30% 下再减少 ~10% 步数并把碰撞 2→0。
- **驻留簇状误检未解决**：S4 能核销（15% 下平均 42.6 单/seed），但核销后新的簇立刻再生成，幽灵建单数反而更多（51 vs 28），频繁切换目标带来 **49 次碰撞**，这是本方向遗留的安全问题，不能写成「已解决」。30% burst 仍 0% 收敛。
- burst 本质是检测端的时间相关误检，调度端只能缓解；根治要靠检测端（跟踪一致性 / 难负样本），或在调度端加「核销后对当前路径平滑切换」+ 全局幽灵率熔断。

### 下一步
- 待用户确认是否提交方向 #1，并决定先修 burst 碰撞还是进入方向 #2（多视角射线三角定位）。

### 2026-12-01 — 连续误检下的规划兜底复测

- 方向 #1 已在本地提交为 `6ae8ca0`。对该版本的 S4 复跑 5 个种子（7–11），15% 连续误检共出现 49 个占障步、111 个墙距小于车体半径的步。三次首次驶入障碍格都由纯跟踪兜底指令触发，距最近一次切换目标有 67–98 步。
- 纯跟踪兜底现在检查本周期的平移是否扫过车体半径膨胀后的障碍格。阻挡时停止平移，保留转向指令。保持 S4 的三帧阈值只加这一校验，15% 连续误检的两类碰撞步均降为 0，但收敛从 4/5 降到 1/5。
- S5 在此基础上采用四帧确认、12 帧窗口，并沿用 S4 的负观测核销和防饥饿。各工况均为 5 个种子，步数上限 3,000。

| 工况 | 原 S4 收敛 | S5 收敛 | S5 平均步数 | 占障步（原 S4 → S5） | 墙距小于车体半径的步（原 S4 → S5） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 无噪声 | 5/5 | 5/5 | 925.8 | 0 → 0 | 0 → 0 |
| i.i.d. 15% | 5/5 | 4/5 | 1352.6 | 0 → 0 | 0 → 0 |
| i.i.d. 30% | 5/5 | 5/5 | 882.6 | 0 → 0 | 3 → 0 |
| burst 15% | 4/5 | 5/5 | 1350.8 | 49 → 0 | 111 → 0 |
| burst 30% | 0/5 | 3/5 | 2357.0 | 0 → 0 | 0 → 0 |

- S5 为 `sim_noise.py --ablation` 的可对照策略。上述数据来自同一组种子，30% 连续误检仍有两轮未收敛。默认配置的无噪声闭环保持 910 步、7/7 任务、0 碰撞。测试为 92 通过、1 跳过，跳过项仅在缺少 torch 时适用。

### 2026-12-01 — 二次停滞后的路径重接

- 借鉴 Nav2 的[位移进度检查](https://github.com/ros-navigation/navigation2/blob/main/nav2_controller/plugins/simple_progress_checker.cpp)与[重规划恢复流程](https://github.com/ros-navigation/navigation2/blob/main/nav2_bt_navigator/behavior_trees/navigate_to_pose_w_replanning_and_recovery.xml)，结合 [Regulated Pure Pursuit](https://arxiv.org/abs/2305.20026) 的运动校验思路。对纯跟踪仍停滞的情况，从实际位姿重规划。起点可通过车体包络检查时，先转向并低速接回新路径，每次重接最多执行 40 个控制周期。
- 原 S5 的三轮失败均有超过 2,000 步的连续零平移。重接后，随机误检 15% 的 seed 10 恢复到 889 步收敛。连续误检 30% 的 seed 11 在 2,148 步收敛。seed 9 完成四个巡检点和三个真实缺陷复检，3,000 步到限时仍有两个不匹配真值的复检任务待处理。
- 五工况、五种子共 25 轮，每轮都完成 7 项真实任务，占障步与墙距小于车体半径的步数均为 0。沿用脚本的队列清空判据，有 24/25 轮收敛，唯一例外是 30% 连续误检的 seed 9。默认无噪声演示为 910 步、7/7、0 碰撞。全量测试 93 通过、1 跳过。

### 2026-12-01 — 分离候选关联与复检任务去重

- 回放 S5 的 30% 连续误检 seed 9。两张残留复检单分别由帧 2545–2547 加 2550、帧 2742–2744 加 2747 触发。第四帧检测距既有候选中心分别为 0.232 m 和 0.822 m，都被原来复用的 1.0 m 任务去重半径纳入同一候选。
- 借鉴 [Stone Soup 多次观测确认](https://stonesoup.readthedocs.io/en/v1.4/auto_tutorials/09_Initiators_%26_Deleters.html) 的候选关联思路，新增独立的 `confirm_radius`。S6 用 0.30 m 做候选跨帧关联，建单后仍按 1.0 m 去重。0.20 m 在原组全部收敛，但补充组的 seed 13 超时，因此 S6 采用 0.30 m 继续验证。
- 种子 7–16 同口径对照，S5 收敛 49/50 轮，S6 收敛 50/50 轮。30% 连续误检平均建单从 22.8 降到 6.5，平均步数从 1970.8 降到 1169.5。原失败 seed 9 从 3000 步仍有待处理任务变为 1159 步清空队列。
- 选定 0.30 m 后再用种子 17–21 验证，新增 25 轮全部收敛。S6 合计 75/75 轮完成 7 项真实任务并清空队列，两种碰撞步统计均为 0。该半径只作为实验参数，真机投影误差条件下仍需校准。全量测试 94 通过、1 跳过。
- 多种子结果已整理为[对照报告](results/noise/noise_s5_s6_multiseed_20261201.md)和[逐轮 JSON](results/noise/noise_s5_s6_multiseed_20261201.json)。新生成的消融图以本次消融的 S0 无噪声均值为参考线。789 步是历史环境恢复基线，910 步是当前默认演示实测。
- 提交前将停滞步数、恢复周期上限、重接速度及重接容差外置到 `decision.yaml`，默认值分别为 10 步、40 周期、0.18 m/s 和 0.25 格。补充配置默认值与自定义值的测试后，全量测试 96 通过、1 跳过。默认无噪声复跑为 910 步、7/7 任务、0 碰撞。30% 连续误检 seed 9 对照仍为 S5 3000 步未收敛、S6 1159 步收敛，两种碰撞步均为 0。

### 2026-12-01 — S6 投影抖动与固定偏差敏感性

- 以本地提交 `4b908fd` 为基准，在 30% 漏检和 30% 连续三帧误检下，对真、假缺陷输出的世界坐标同时施加单轴标准差 σ ∈ {0, 0.05, 0.10, 0.20} m 的独立二维高斯抖动和世界 +x 方向偏移 ∈ {0, 0.10, 0.20, 0.30} m。测试四档关联半径，每组合固定使用种子 7–21，每轮最多 3000 步，共 64 组、960 轮。

| 候选关联半径 | 真缺陷复检 | 队列收敛 | 平均幽灵建单 | 平均步数 |
| --- | ---: | ---: | ---: | ---: |
| 0.0 m（沿用 1.0 m） | 701/720（97.4%） | 205/240 | 18.35 | 1942.3 |
| 0.20 m | 692/720（96.1%） | 233/240 | 1.38 | 1109.2 |
| 0.30 m | 707/720（98.2%） | 229/240 | 3.34 | 1256.3 |
| 0.50 m | 703/720（97.6%） | 223/240 | 8.43 | 1545.6 |

- 0.30 m 在本网格的真缺陷复检率最高。偏移 0 与 0.10 m 两档各复检 180/180，偏移 0.20 与 0.30 m 分别为 177/180 和 170/180。σ = 0.20 m 且偏移 0.30 m 时复检 42/45、收敛 12/15。该半径有 6 轮清空队列但漏复检，因此队列收敛率与真缺陷复检率需要同时报告。
- 全部 960 轮的占障步和近障步均为 0。幽灵建单按定位距全部真实缺陷均超过 1.0 m 统计，包含后续销单。真值邻域内的假检测可能被计入真值邻域。固定偏移只覆盖单方向平移，真机相机姿态误差和距离相关偏差仍需验证。0.30 m 继续作为实验配置。
- 使用工作区 Python 执行 `scripts/sim_projection_sensitivity.py --out-dir "$out" --workers 12`，参数由 `configs/projection_sensitivity.yaml` 提供。零扰动对照与 25 条历史记录的共同字段逐项一致，全量测试 96 通过、1 个预期跳过。报告、逐轮 JSONL、汇总 CSV 和热图位于工作区 `.tmp_stage4/s6_projection_sensitivity/`。

### 2026-12-01 — 第 3 阶段 A：架高缺陷的多视角定位

- 新增可选三维定位。基于已标定的相机和与帧同步的车体位姿，检查位移、视差、正深度及重投影误差，至少三个有效视角才能输出 `world_xyz`。调度器继续使用其中的平面坐标。默认 `triangulation.enabled: false`，沿用地面投影。[COLMAP 三角定位实现](https://github.com/colmap/colmap/blob/main/src/colmap/estimators/triangulation.cc) · [多视角三角定位研究](https://arxiv.org/abs/2008.01258)
- 将场景的三个缺陷架高到 0.30、0.55、0.85 m。初版按种子 7–21、三档像素抖动、两种定位方法跑完 90 轮。零抖动下真实复检从地面投影的 15/45 提到多视角的 45/45。2 px 下，多视角复检 35/45，仅 16.7% 的缺陷检测帧输出三维位置。证据位于 `.tmp_stage4/stage3_multiview/`。

### 2026-12-01 — 超时与漏定位的两处修复

- **跨帧关联**：在 2 px 固定回放中，旧策略有 3700 次观测因关联歧义被跳过。引入已验证轨迹优先、暂定轨迹连续性和同帧一对一约束后，同样 6012 次检测的三维输出由 1004 增至 3150（16.7% → 52.4%）。闭环真实复检由 35/45 提至 40/45。证据位于 `.tmp_stage4/stage3_multiview_recovery/`。[Deep SORT 分级关联](https://github.com/nwojke/deep_sort/blob/master/deep_sort/tracker.py)
- **稀疏路径预瞄**：seed 16 在同一路径上绕行，最后 500 步中 191 步选择了身后的路径起点，预瞄目标切换 17 次。整段插值的对照会降低真实复检率。最终在同一路径发生两轮往返后，才将当前位置投影到线段并沿弧长取前视点。开启实验配置 `dwa.lookahead_oscillation_cycles: 2` 后，seed 16 由 3000 步超时变为 1148 步完成 7/7 项真实任务。其余 89 轮复跑与配对历史结果逐字段相同。配置默认值为 `0`，关闭该恢复逻辑。检测证据位于 `.tmp_stage4/stage3_navigation_progress/`。[Nav2 预瞄方案](https://github.com/ros-navigation/navigation2/blob/main/nav2_regulated_pure_pursuit_controller/README.md)
- 2 px 下种子 7–21、22–36 的多视角组均为真实复检 42/45、队列收敛 15/15。导航修复复测的 120 轮中，两种碰撞步均为 0。全量测试 103 通过、1 个预期跳过，默认无噪声巡检仍是 910 步、7/7、0 碰撞。逐轮数据位于 `.tmp_stage4/stage3_navigation_final/` 和 `.tmp_stage4/stage3_navigation_holdout/`。

### 2026-12-01 — 六次漏复检归因与极线补救取舍

- 六次都漏掉同一架高闪络缺陷 `(1.2, 4.0, 0.85) m`。每轮看到了 18–95 次，但匹配将观测分散成多个短轨迹，三维输出和真值附近的复检建单均为 0。诊断时用仿真真值归组，同一批带噪观测在六轮里均能通过原三角求解。证据位于 `.tmp_stage4/stage3_missed_defects/`。
- 图像极线线段探针在 5 px 门限下，将已知真配对通过数从 127/266 提至 237/266。随后用 360 个同类不同目标的合成负配对检验，两道门限均误接纳 138 对。该测试刻意覆盖接近同一极线的情形，不代表实景误接纳率。
- 将线段门限作为暂定轨迹的低优先级补救，六次原漏检中找回 4 次。完整 30 种子对照中，原组 42/45 → 44/45，补充组 42/45 → 41/45，额外建单代理计数从 19 增至 30。两版均 30/30 收敛，两类碰撞步为 0。因补充组退化且额外建单增加，未将补救接入源码。证据位于 `.tmp_stage4/stage3_epipolar_negative/`。[COLMAP 几何验证](https://github.com/colmap/colmap/blob/main/doc/cli.rst) · [极线误差研究](https://arxiv.org/abs/2008.01254)
- 待验证第三个视角能否否决错配。验收同时看真实复检、同类误关联、建单和两种碰撞步。真机框中心稳定性、镜头畸变和位姿同步仍未验证。方向 B 的 GPU 实算、FBID 评测及 LaTeX 编译另行验收。
- 本地提交仍为 `4b908fd`。第 2 阶段实验代码、第 3 阶段定位与导航改动及本工作日志待审查，实验产物保留在 Git 忽略目录。

### 2026-12-02 — 第三视角一致性探针

- 借鉴 [COLMAP 的轨迹补全](https://github.com/colmap/colmap/blob/main/src/colmap/sfm/incremental_triangulator.cc) 和[多视角重投影内点检查](https://arxiv.org/abs/2008.01258)，只对原匹配未通过的暂定轨迹尝试极线补救。要求已有两个保留视角，新观测与它们有足够基线，且同一个三维点能解释三个视角。
- 2 px 受控三元组中，三视角一致性使负配对误接纳从 47/120 降至 12/120，真配对通过也从 27/30 降至 22/30。30 轮 2 px 闭环中，原种子组真实复检从 42/45 降至 40/45，补充组从 42/45 降至 41/45，原六次漏复检均未找回。两版均 30/30 收敛、两种碰撞步均为 0。
- 当前暂定轨迹只在已攒够两个视角时能用这道检查。下一步可在固定回放中暂存未决观测，让第三个视角同时检验备选关联，比较找回率与同类错配，再决定是否接入闭环。本版只运行临时探针。脚本、逐轮 JSON 和日志位于 `.tmp_stage4/stage3_third_view/`。

### 2026-12-02 — 延迟关联的固定回放

- 借鉴 [Reid 的多假设跟踪](https://graphics.stanford.edu/courses/cs428-03-spring/Papers/readings/CollaborativeProcessing/Reid_MHT_ieee_trans_ac_1979.pdf)与 [COLMAP 的多视角重投影验证](https://github.com/colmap/colmap/blob/main/src/colmap/sfm/incremental_triangulator.cc)，在离线探针中暂存尚未定位的观测。复用 90 帧窗口、基线、5 px 门限和 8 视角上限，按内点数和误差排序。同样内点数的备选解相距超过 0.30 m 时暂缓输出。
- 六个漏检的目标独立回放中，4 个种子至少输出一次落在真值 1 m 平面范围内的位置。seed 17 无解，seed 31 仅输出超出真值范围的解，seed 29 同时输出正确和超范围解。该回放只包含各自缺失目标的观测。
- 在 2 px 的同类交叉目标探针中，正常同目标输出 28/30；同极线和近极线换目标分别仍输出 26/30、19/30，其中 17 次、12 次的位置与当前目标相差超过 0.30 m。几何候选仍有身份歧义，未进入闭环或改业务源码。脚本和结果位于 `.tmp_stage4/stage3_delayed_association/`。

### 2026-12-02 — 主动选视角仿真

- 未在 Demos 找到可识别的连续实拍视频、录制包或配套位姿 CSV，先用原两组同类极线冲突做受控仿真。借鉴[主动多视角识别](https://www.sciencedirect.com/science/article/pii/S0921889016303554)的选视角思路，复用膨胀地图和 A*。从两候选均可见的可达机位中，优先选能拉开投影距离且行程最短的位置。比较原机位、最近机位和主动机位。
- 每组两个真值方向各用种子 7–36，共 60 次，检测像素抖动 σ = 2 px。理想主动机位的两组均为 56/60 正确、0 错判。加入现有 DWA 到站误差与原地转向后，两组分别为 55/60、56/60 正确，仍为 0 错判。主动机位共用 46 个仿真控制周期，移动 0.322 m，最近机位为 15 周期、0.106 m。两类碰撞步均为 0。这里验证的是一次补拍，未模拟全巡检队列。
- 主动机位的两候选三维坐标加入独立单轴 σ = 0.05 m 高斯误差后，正确数降为 11/60、9/60，错判为 6/60、3/60。选视角有效性依赖候选位置精度。下一步可检验不确定范围内的保守分离度，或使用实拍稳定特征作为独立证据。本轮未接入调度或修改业务源码。脚本、日志和 JSON 位于 `.tmp_stage4/stage3_active_view/`。

### 2026-12-02 — 候选位置不确定时的保守选视角

- 借鉴 [Dunn 与 Frahm 的不确定性选视角](https://www.bmva-archive.org.uk/bmvc/2009/Papers/Paper436/Paper436.html)，在原 2 m 行程预算和每组 32 个候选机位上，将每个候选三维点扩展为有界立方体，用角点投影凸包估计图像区域。在每侧保留 5 px 容差及额外 1.5 px 判别余量，要求凸包间投影间距至少 11.5 px，并用现有 DWA 的实到位姿复核。该立方体半宽是确定性边界，与前一轮的高斯标准差口径不同。
- 零不确定性时，两组均有 6 个规划机位通过，DWA 到达复核分别得到 14.19 px、14.03 px。半宽 ±0.5 cm 时各有 3 个规划机位通过，±1 cm 时各有 1 个，但实际到位后均未通过。±2.5 cm 时两个场景的最佳规划机位只剩 7.26 px、7.29 px，已低于门限。±5 cm 时两个凸包即使在最佳采样机位也重叠。
- 结论仅覆盖两组场景、2 m 预算、0.2 m 机位采样和当前 DWA 到站容差。暂无证据支持仅靠当前三维候选驱动可靠补拍。下一步优先验证框内稳定特征，或先用更多高质量观测缩小三维位置范围。实验未接入调度，业务源码保持原样。数据位于 `.tmp_stage4/stage3_robust_active_view/`。

### 2026-12-02 — 从像素观测估计三维位置范围

- 固定相机位姿，对保留的像素观测按单轴 2 px 扰动 128 次并复用原三角求解。至少 90% 重求解成功才输出范围。比较包含同一批中心样本的等边立方体和沿样本主轴的包围盒。中心样本按标准化距离保留 95%，这个比例是实验参数。
- 六个漏检目标按已知身份回放时，第一次解出三维点都只有 3 个视角，成功重求解为 68–104/128，六轮都未达到门槛。继续观察后，5/6 在第 4 或第 5 个独立视角达标，两种包围盒都覆盖这 5 个真值。seed 17 的最多成功次数为 115/128，略低于要求的至少 116 次。
- 两组极线冲突各跑 15 个种子，各有 11 轮能生成两处范围。在这 22 轮中，等边立方体覆盖 44/44 个真值，主轴包围盒覆盖 42/44。两种范围都未在原 2 m 预算找到达到 11.5 px 门限的规划机位。把四帧中的最后一帧换成另一个同类目标后，原拟合仍在 25/30 轮通过最后一帧门限。位置范围以对应关系正确为前提，身份仍需独立证据。
- 部分范围能随视角增加而稳定，但这批数据不支持自动补拍或自动建单。实验在 `.tmp_stage4/stage3_estimated_uncertainty/`，未修改业务源码。

### 2026-12-02 — 框内特征身份验证探针

- 工作区未找到可识别的连续实拍及配套位姿。使用已安装的 OpenCV，借鉴[前后向光流示例](https://github.com/opencv/opencv/blob/4.x/samples/python/lk_track.py)，先测合成短序列。对照框候选、框内光流前后向复核和复核后局部图像相似度。种子 7–36，每种纹理或遮挡情况 30 次，包含 2 px 框偏移抖动和亮度变化。
- 同目标 30/30 通过。不同纹理换入及完全遮挡均为 0/30；重复纹理但缺陷位置不同，光流误通过 2/30，叠加局部相似度后为 0/30。完全相同纹理的同类目标换入仍为 30/30 误通过。结果说明连续跟踪是有用证据，但相同外观仍无法单凭图像确认身份。
- 真实验证需要连续图像、同步位姿、可核对的实例身份，还要覆盖视角变化、反光和遮挡后重现。实验未接入业务链路，脚本及逐轮结果位于 `.tmp_stage4/stage3_visual_identity/`。

### 2026-12-02 — 模拟资产台账辅助关联

- 借鉴 [Tree-SLAM 的固定设备关联](https://doi.org/10.1016/j.atech.2025.101439)和 [BPDA-SLAM 的多候选关联](https://arxiv.org/abs/2606.04618)。用已知安装位置构造模拟台账，并注入固定的坐标和位姿误差。匹配器只接收资产 ID、安装坐标、观测像素和位姿，至少三个位置独立的视角支持才关联。探针仅测资产位置先验，未使用邻接关系或缺陷标签。
- 六个原漏检的固定回放中，使用精确台账并启用地图视线检查，六轮都只有两个有票的独立视角，故 0/6 能确认。仅在离线对照关闭二维地图的视线检查后，三个噪声档均为 6/6。旧仿真检测器按视场与距离生成观测，未按二维地图做遮挡，不能把这一对照当作真实找回率。
- 台账和位姿平移单轴 σ = 0.05 m、偏航 σ = 0.5° 时，同极线和近极线两组合计 120 轮，完整台账正确 23、错配 19、未决 78。移除真实资产后，104/120 仍被错配给登记邻居。当前资产位置匹配缺少足够强的未知资产判断。下一步应先统一检测和关联的遮挡口径，再验证未知资产拒绝及邻接证据。未接入业务链路。证据位于 `.tmp_stage4/stage3_asset_association/`。

### 2026-12-02 — 统一地图遮挡与未登记资产否决

- 离线仿真让检测和资产匹配都检查同一张原始栅格的平面视线，原有置信度和像素随机采样顺序继续保留。2 px、种子 7–36 的 30 轮中，模拟检测器生成 11586 个缺陷观测，2209 个被视线规则挡住。真缺陷复检从旧仿真的 84/90 变为 62/90，30/30 清空队列，120/120 巡检点完成，两种碰撞步均为 0。这是改变遮挡模型后的对照；二维栅格不描述障碍高度。
- 在一致遮挡口径下重新回放原六个失败种子。精确台账能确认 1/6，加入 5 cm 平移和 0.5° 偏航标准差后，三视角投票仍仅确认 1/6，加序列冲突否决后为 0/6。
- 借鉴[概率关联的空假设](https://arxiv.org/abs/1909.11213)，试验若某个独立视角明显不符合候选的投影，则保持未决。两组合计 120 轮的未登记资产对照中，精确台账时错配由 43 降至 5，完整台账真匹配也由 95 降至 83；有 5 cm 和 0.5° 误差时，未登记错配只由 104 降至 103。单靠当前序列几何约束仍难以确认未知资产，后续应加入可核对的邻接或外观证据。
- 本轮是仿真探针，未合并业务代码或更改旧基线。脚本和逐轮数据位于 `.tmp_stage4/stage3_visibility_and_unknown/`。

### 2026-12-02 — 同帧邻近设备校正探针

- 借鉴 [Tree-SLAM 的已确认邻居](https://doi.org/10.1016/j.atech.2025.101439)，用同帧身份已知的邻居像素校正车体平移和偏航，再匹配待确认资产。沿用两组极线冲突，每档两组各 60 轮，固定种子 7–36，比较原规则、邻居校正、邻居校正加序列否决。中等噪声档平均每帧可用 1 个已知邻居。
- 台账与位姿平移单轴标准差同为 5 cm、偏航为 0.5° 时，完整台账的平均平面位姿误差从 5.27 cm 降至 4.46 cm，正确、错配仍是 23/120、16/120。未登记资产被错配的次数在原规则、邻居校正、再加否决下分别为 105、108、104。
- 拆分误差后，只给位姿加同档误差且台账准确时，邻居校正把正确匹配从 39/120 提到 77/120，未登记错配从 99/120 降到 72/120，加否决为 29/120。位姿准确但台账有 5 cm 误差时，完整台账仅 24/120 正确，加否决仍有 105/120 个未登记目标错配。当前场景中，校正位姿可以缓解位姿偏差，单独校正无法消除设备坐标误差造成的身份歧义。
- 探针假设邻居 ID 已知，只验证邻居辅助位姿校正。真实台账精度、邻居识别和直接使用相对布局的关联仍待验证。结果位于 `.tmp_stage4/stage3_neighbor_anchor/`，未接入业务代码。

### 2026-12-02 — 直接使用同帧相对布局

- 延续 Tree-SLAM 的邻接思路。这次直接比较目标和已知邻居的像素位移，将公用台账偏移、局部测量误差、位姿误差一起传播到像素残差。两组极线冲突，每个工况固定种子 7–36，完整与缺失台账各 120 轮，五个独立视角，使用同一投票和否决规则。
- 台账整体标准差 5 cm、相对位置各自标准差 1 cm 时，绝对位置和相对布局分别正确 6/120、20/120；完整台账分别错配 0、2，未登记资产分别错配 105、87。仅有独立 5 cm 设备误差时，正确数反而由 21/120 降至 14/120，未登记错配仍为 110/120。整体与局部误差均为 5 cm 时，正确 18 → 15，未登记错配 108 → 111。
- 相对布局仅在整体偏移占主导且局部间距较准时有收益，尚不能可靠拒绝未登记设备。该探针仍假设邻居身份已知。业务源码未改；结果位于 `.tmp_stage4/stage3_relative_layout/`。


### 2026-12-02 — 公开实拍视频的绝缘子跟踪与离画串台

- 用人工候选框复核光流关联。第一份带检测叠层的无人机视频中，背景运动补偿让相邻帧可见目标的正确关联从 12/17 增至 15/17。同一视频的另一段从 13/24 增至 15/24。两段均未观察到错配，但仍有漏跟。独立来源 Aérovue 的 CC BY 3.0 视频中，两组方法在玻璃双串片段均为 8/8，在 V 形组件左右分支均为 12/12。后者按分支计分。证据在项目根目录的 `.tmp_stage4/stage3_recorded_replay/`，对应 `public_clip_motion_v1/`、`public_clip_holdout_v1/` 和 `aerovue_survey_v1/`。
- 在 Aérovue 连续镜头上固定裁剪窗口，让左侧 A 随画面运动越过边缘，右侧 B 留在窗口。沿用同一批人工框、帧对和阈值。短区间共 4 次可见目标关联，普通光流直接跨帧认对 1 次，逐帧传递特征点认对 3 次。三个长区间共用一次离画事件。直接跨帧均拒绝 A、漏掉 B，逐帧传递均把 A 的身份给了 B，同时丢失 B 原来的身份。
- 第 1530→1584 帧，A 起始框的 40 个点剩 24 个，终点全部落进 B 框。B 起始框的 40 个点剩 30 个，仅 1 个落进 B 框。该结果证实逐帧跟踪可能串台。当前仅在终点评分，首次串台时刻、自然离画下的发生率及遮挡后重现仍待验证。逐帧方案保留为离线实验。
- 接手复核可从 `aerovue_exit_v1/annotations.json` 查看裁剪窗口与帧对，从 `aerovue_sequential_v1/result.json` 查看逐帧存活点数与终点票数，从 `aerovue_sequential_v1/endpoint-1530-1584.png` 查看串台实例。以上路径均相对于同一回放目录，原始视频和证据保存在本地 Git 忽略目录。

### 2026-12-03 — 实拍跟踪复测、相机运动补偿与 Boardman 标注复核

在 Dalekovod、Ruthin 和 Boardman 三段视频上沿用预先冻结的帧对、标注框和投票规则。下表分母为终点仍可见的目标观测数，同一目标可出现在多个重叠区间。Aérovue 的历史串台片段单列核查。

| 冻结标注下的可见目标正确数 | Dalekovod | Ruthin | Boardman | 合计 |
|---|---:|---:|---:|---:|
| 矩形框选点 | 6/10 | 15/15 | 8/9 | 29/34 |
| GrabCut 掩膜选点 | 6/10 | 5/15 | 0/9 | 11/34 |
| GrabCut 少于 4 个起始点时退回矩形框 | 6/10 | 15/15 | 8/9 | 29/34 |
| 上述回退规则加相机运动补偿 | 10/10 | 15/15 | 8/9 | **33/34** |

- **起始选点。** Ruthin 和 Boardman 共出现 12 个空掩膜，其中 11 个在腐蚀前已为空。采用 4 点回退规则后，两段分别多跟对 10 次和 8 次。Aérovue 的 6 个起始框均有足够的掩膜特征点，7/7 个可见终点跟对，同一次裁剪离画的 3 个终点均正确拒绝关联。该片段未覆盖触发矩形回退后再离画的情况。[冻结复测](../.tmp_stage3_independent_retest/frozen_run_01/STAGE3_REPORT.md) · [回退对照](../.tmp_stage4/seed_fallback_01/REPORT.md)
- **相机运动。** Dalekovod 第 64→65 帧，下方串的标注中心向上移动 40.5 px。用相邻图像估计整幅画面的运动，并给双向光流提供初始位置后，从第 63 帧起跟的三串在第 65 帧都认对。四段录像共 52 个终点，改善的 4 个均来自同一镜头下方串的重叠区间，其余 48 个判定相同，两组均无错配。上方两串的 8 次离画终点拒绝均来自同一次自然离画。右上串在第 66 帧仍部分可见时已丢光点，比首次标为离画的第 67 帧早一帧。[逐帧诊断](../.tmp_stage4/dalekovod_motion_01/diagnosis.json) · [运动补偿对照](../.tmp_stage4/motion_seed_ab_01/REPORT.md)
- **Boardman 评分框。** 第 1000→1070 帧右串向左移动，冻结框中心却右移 31.5 px。保持原有 26 点轨迹和 10 票门槛，仅替换终点评分框，右串得票由 5 增至 24。此时 Boardman 仍为 8/9，另一条从旧框起跟的中串仅得 12 票，门槛为 13。对三个关键帧的九个框按同一标准复核，并同时使用候选起始框和评分框后，Boardman 为 9/9，开启运动补偿的三段合计为 **34/34（事后单人复核）**。跟踪算法与投票规则相同。正式引用沿用冻结标注的 **33/34**。[原框与候选框叠图](../.tmp_stage4/boardman_audit_01/review_overlay.png) · [重评明细](../.tmp_stage4/boardman_audit_01/rescore.json)
- **交接。** 下一步由第二位审阅者依据三个关键帧的无框原图独立核对 Boardman 九个框，再决定是否采纳候选标注。Dalekovod 的边缘提前漏跟和遮挡后重现仍待验证。上述方法均停留在离线回放阶段，证据保存在本地 Git 忽略目录。[无框原图](../.tmp_stage4/boardman_audit_01/landmarks.png) · [候选标注](../.tmp_stage4/boardman_audit_01/boardman_review_v2.json) · [复核报告](../.tmp_stage4/boardman_audit_01/REPORT.md)

### 2026-12-03 — Boardman 九框 AI 再次复核与勘误版采纳登记

- **复核口径与标注采纳。** 由 Gemini 完成 AI 再次复核：本会话早先曾见过原冻结标注，但在凭无框原图与像素刻度盲标锁定 `independent_boxes.json`（SHA-256 `77d02442...bd085`）前，未读取 `boardman_review_v2.json` 及其报告和叠图。锁定版与 `v2` 在三个关键帧九个框上的 IoU 为 0.869–0.921（均值 0.887）、中心差 0.00–4.03 px（均值 2.23 px），9/9 支持 `v2`，共同证实原冻结框在第 1035、1070 帧向右反偏（1070 帧右串中心右偏 57.5 px，IoU 0.148）；`v2` 与再次复核版仅在边界留白及前景导线遮挡收口处差 1–4 px，不改变任何终点判定。现确认采纳 `boardman_review_v2.json` 作为 Boardman 勘误版，保留原冻结标注不变，`independent_boxes.json` 作为再次复核证据归档。[勘误版标注 v2](../.tmp_stage4/boardman_audit_01/boardman_review_v2.json) · [再次复核归档标注](../.tmp_stage4/boardman_second_review_01/independent_boxes.json) · [原冻结标注](../.tmp_stage3_independent_retest/stage3_frozen_annotations.json)
- **成对重算与并列得分。** 固定原有全图运动矩阵、4 点矩形回退规则、双向光流参数和投票门槛重算：仅替换终点评分框时，Boardman 总分仍是 **8/9**，但右串与中串判定互换——右串 `V_R`（1000→1070）由原 5/10 票漏跟转为认对（`v2` 为 24/10 票、再次复核版为 23/10 票），中串 `V_C`（1035→1070）由冻结框的 29 票降至 12 票，低于 13 票门槛。原轨迹 34 个存活点中，12 个位于修正后的中串框内，22 个在框外；点的物理归属未逐点验证。起始框与评分框同步换用勘误版（或再次复核版）后，Boardman 在运动补偿关闭与开启下均为 **9/9**（`V_R` 1000→1070 为 25/9 或 23/9 票，`V_C` 1035→1070 为 14/6 或 13/6 票）。三段独立复测视频在开启相机运动补偿时的可见目标正确数并列记为：**冻结版 33/34、勘误版 34/34**（关闭运动补偿时分别为 29/34、30/34；Aérovue 可见终点 7/7，离画拒绝 3/3，指定终点无错配）。[逐项评分](../.tmp_stage4/boardman_second_review_01/second_review_rescore.json) · [候选版重评对照](../.tmp_stage4/boardman_audit_01/rescore.json) · [九框几何对比](../.tmp_stage4/boardman_second_review_01/geometry_comparison_9boxes.json) · [三版九框叠图](../.tmp_stage4/boardman_second_review_01/three_versions_9boxes_overlay.png) · [分歧与落点放大叠图](../.tmp_stage4/boardman_second_review_01/discrepancy_zoom_comparison.png) · [锁定自检叠图](../.tmp_stage4/boardman_second_review_01/independent_boxes_overlay.png) · [再次复核报告](../.tmp_stage4/boardman_second_review_01/REPORT.md)
- **状态与下一步。** 本步仅登记台账，未改业务源码或覆盖历史文件。Boardman 勘误版各起始框的 GrabCut 选点数均为 0，均触发矩形回退；Dalekovod 右上串第 66 帧提前一帧漏跟留待下一阶段诊断。

### 2026-12-03 — Dalekovod 右上串第 66 帧提前漏跟诊断与离线对照收口

- **可见范围与逐点核查。** 核对第 65、66、67 帧无框原图：右上串 `U_R` 在第 66 帧仍有底部尾端可见（`y∈[0, 14)`，原标注框 `[579, 0, 596, 17)`），第 67 帧完全越过顶边离画。开启相机运动补偿时，从第 58 帧与第 63 帧起跟的两条不同起点轨迹在第 65 帧分别剩 4 点与 5 点；到第 66 帧，各有 3 点与 4 点预测及局部投影均在 `y < 0` 画外（原有特征已离画），两条轨迹在可见尾端上各剩同一个特征（`58#2` 与 `63#5`）在原 `19×19, maxLevel=2` 金字塔光流下因正向 `s1=0` 丢失，未决点为 0。金字塔跨界大窗口采样 `BORDER_REFLECT_101` 顶边镜像填充（伴随上段主干出画）是可能的失效原因。[无框原图核查](../.tmp_stage4/dalekovod_ur_frame66_01/unboxed_frames_65_66_67.png) · [关键帧轨迹叠图](../.tmp_stage4/dalekovod_ur_frame66_01/keyframe_tracks_65_66_67.png) · [局部窗口对照图](../.tmp_stage4/dalekovod_ur_frame66_01/per_point_patches_65_vs_66.png) · [逐点明细 CSV](../.tmp_stage4/dalekovod_ur_frame66_01/ur_65_66_point_table.csv) · [逐点诊断 JSON](../.tmp_stage4/dalekovod_ur_frame66_01/ur_65_66_point_diagnostics.json)
- **离线最小对照与终点核对。** 维持 `fb_px = 1.0` 与 4 票保底等现有阈值不变，仅对运动补偿预测位置在画内且距边界不足 9 px 的点改用 `maxLevel=0, winSize=11×11` 单层局部精修后，两条轨迹在第 66 帧各找回这同一个尾端特征（`fb_err` 分别为 0.54 px、0.61 px），各得 1 票，仍低于 4 票门槛。本镜头观察中，第 66 帧 `U_R` 画内仅剩约 25%–30% 串高的窄尾端，且两组起始选点落在该尾端上的均只有这 1 个角点。按冻结标注比较四段视频，52 个指定终点均无身份判定变化（三段独立复测可见终点 33/34；Dalekovod 离画拒绝 8/8，为同一自然离画事件的重复终点观测；Aérovue 可见 7/7、离画拒绝 3/3；指定终点均无错配）。Boardman 勘误后合计 34/34 来自前一阶段的标注重评，本轮边缘精修仅使用冻结标注。[离线最小对照](../.tmp_stage4/dalekovod_ur_frame66_01/minimal_control_check.json) · [窗口与层数消融](../.tmp_stage4/dalekovod_ur_frame66_01/ablation_65_66.json) · [诊断报告](../.tmp_stage4/dalekovod_ur_frame66_01/REPORT.md)
- **收口口径。** 维持现有阈值与跟踪配置不变，边缘单层精修留作离线对照；保留原始 JSON、CSV 与图片证据，未修改业务源码。

### 2026-12-03 — 连续实拍帧的运动补偿关联接入检测事件

- 在 `InspectionPipeline.process(Frame)` 接入可选的相邻图像运动估计和双向光流。通过唯一匹配的同类检测框沿用 `visual_track_id`，检测事件和台账可读取该字段。`configs/pipeline.yaml` 的 `visual_tracking.enabled` 默认关闭。连续图像缺失时清空跟踪状态，未将图像身份用作复检建单或三维点的确认依据。
- 通过主流程重新读取四段录像，使用既定起点和终点人工框作为检测输入，中间帧只提供图像。冻结标注的 52 个身份判定逐项复现，三段独立视频可见目标为 33/34。Boardman 勘误版的 9 个终点另行重放并全部跟对。Aérovue 的同一裁剪离画事件仍为可见 7/7、离画拒绝 3/3。[逐终点对照](../.tmp_stage4/pipeline_visual_01/replay.json)
- 使用已有 `real_ca_v8n/weights/best.pt` 在 GPU 上检测 FBID 测试集的首张图片及其平移副本，两帧均检出两个目标，两个身份均延续并写入台账。这是检测器到台账的接口检查。整段实拍视频的逐帧 YOLO 身份精度、实时延迟和对复检任务的影响仍待独立评测。[检测事件台账](../.tmp_stage4/pipeline_visual_01/real_ledger.jsonl)
- 完整测试 105 通过、1 个预期跳过。默认无噪声仿真 910 步，完成 7 个任务，待办 0，碰撞 0。[pytest 日志](../.tmp_stage4/pipeline_visual_01/pytest-final.txt) · [仿真摘要](../.tmp_stage4/pipeline_visual_01/demo/benchmarks/pipeline_20261203.json)

### 2026-12-04 — NO-GO 主线收尾与证据封存

- 第五阶段 B4 未达到冻结验收。Holm 校正后主比较均未达到预设显著性标准，高误差下未建立相对 B1 的真实复检完成率非劣效。确认与建单签名一致，幽灵任务差异主要出现在派工入口。收益排序与最近目标、最小新增路径高度重合。30 秒全局上限使总时间失去区分度，大标定偏差的真实来源定位超差须与纯背景幽灵分离报告。[负结果](insulator_guardian/STAGE5_NEGATIVE_RESULTS.md)
- 两个单因素开发臂均未通过门槛。正式校准器仍缺失，三个划分均为 `data_gap`。早期身份跟踪和实拍缓存回放属历史工程证据，本主线仍缺真实缺陷跨帧标注验证及真机闭环证据。[研究状态](insulator_guardian/PROJECT_RESEARCH_STATUS.md) · [证据矩阵](insulator_guardian/RESEARCH_EVIDENCE_MATRIX.md)
- 正式 2,688 次运行和第六阶段 108 次开发验证保持原路径。第五、六阶段目录作为只读档案访问，未更改目录权限。默认仍为 `legacy_k_confirm`＋`fifo`。实验脚本、失败日志和回归测试继续保留。[复用入口](insulator_guardian/REUSABLE_ASSETS.md) · [NO-GO 收尾与恢复](insulator_guardian/NO_GO_CLOSURE.md) · [校验与测试记录](results/research_closure_no_go/archive_verification.json)
- **冻结状态：`FROZEN_NO_GO`** — 已完成只读档案核验、冻结清单生成与本地快照标记，详见 [FROZEN_STATE.md](insulator_guardian/FROZEN_STATE.md)。
