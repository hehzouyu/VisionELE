#!/usr/bin/env python
"""视觉-决策误差传播仿真：把检测器的漏检/误检按实测比例注入闭环，看任务侧怎么变。

动机：端到端 demo 用的是「完美」仿真检测器（只负责几何投影，不回答准不准）。
真实权重在困难测试集上的逐类 P/R 大约是 broken P 0.85 / R 0.86、normal P 0.99 / R 0.99，
所以这里按可调的漏检率 p_miss 与误检率 p_fp 建模，观察：
    完成任务数、缺陷复检任务数、平均步数、碰撞、误检引入的额外任务。

用法：
    python scripts/sim_noise.py                 # 默认跑 clean / measured / severe 三档
    python scripts/sim_noise.py --p-miss 0.3 --p-fp 0.1 --out-dir ../results/noise
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.integration.pipeline import InspectionPipeline
from src.integration.scene import build_inspection_field
from src.integration.schema import Detection, DEFECT_CLASS_IDS
from src.integration.coords import CameraModel, pixel_to_ground
from src.integration.sim_detector import SimulatedDetector
from src.utils.config import cfg_get, load_config, resolve_path
from src.utils.io import date_tag, ensure_dir, save_json
from src.decision.map import FREE

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONF_JITTER = 0.05


@dataclass(frozen=True)
class ProjectionNoise:
    """地面投影坐标的实验扰动，长度单位均为米。"""

    sigma: float
    bias_xy: tuple[float, float]


class NoisyDetector:
    """包一层检测噪声：按类别丢弃检测（漏检），并以 p_fp 注入假缺陷（误检）。

    支持两种误检模式：
    - ``iid``（默认，保持 2026-11-02 历史口径）：每帧以 ``p_fp`` 概率在全图随机可通行点注入单帧误检；
    - ``burst``（视锥反光驻留误检压力测试）：相机画面内随机像素投射到前方可见地面产生假热点，
      并在同一世界坐标处连续驻留 ``burst_len`` 帧（模拟反光金属件/阴影连续数帧产生同位置假框，
      直接击穿仅靠滑动窗口 K 帧的过滤器，考验视锥 Log-Odds 负观测主动核销能力）。
    """

    def __init__(
        self,
        base,
        gridmap,
        p_miss: float,
        p_fp: float,
        seed: int = 0,
        fp_mode: str = "iid",
        burst_len: int = 3,
        camera: CameraModel | None = None,
        projection_noise: ProjectionNoise | None = None,
    ):
        self.base = base
        self.gridmap = gridmap
        self.camera = camera or getattr(base, "camera", None) or CameraModel()
        self.max_range_m = float(getattr(base, "max_range_m", 6.0))
        self.p_miss = float(p_miss)
        self.p_fp = float(p_fp)
        self.fp_mode = str(fp_mode)
        self.burst_len = max(1, int(burst_len))
        self.rng = random.Random(seed)
        self.seed = seed
        self.projection_noise = projection_noise
        self._burst_xy: tuple[float, float] | None = None
        self._burst_left: int = 0
        self.stats = {"calls": 0, "dropped": 0, "injected": 0, "bursts": 0}

    def _random_free_point(self) -> tuple[float, float]:
        gm = self.gridmap
        for _ in range(64):
            x = self.rng.uniform(0.5, gm.size_m[0] - 0.5)
            y = self.rng.uniform(0.5, gm.size_m[1] - 0.5)
            if gm.is_free_world(x, y):
                return x, y
        return gm.size_m[0] / 2.0, gm.size_m[1] / 2.0

    def _random_fov_free_point(self, pose) -> tuple[float, float]:
        """在当前相机可见地面带内采样一个真实可通行的反光误检点。"""
        gm = self.gridmap
        cam = self.camera
        for _ in range(48):
            u = self.rng.uniform(40.0, cam.width - 40.0)
            v = self.rng.uniform(cam.cy + 20.0, cam.height - 30.0)
            pt = pixel_to_ground(cam, pose, u, v)
            if pt is None:
                continue
            dist = math.hypot(pt[0] - float(pose[0]), pt[1] - float(pose[1]))
            if dist <= self.max_range_m and gm.is_free_world(pt[0], pt[1]):
                if gm.line_clear_world((float(pose[0]), float(pose[1])), pt, step=gm.resolution):
                    return pt
        return self._random_free_point()

    def __call__(self, frame):
        dets = list(self.base(frame))
        self.stats["calls"] += 1
        kept = []
        for det in dets:
            # 缺陷类漏检率用 p_miss，普通类按实测 0.99 取十分之一
            p = self.p_miss if det.class_id in DEFECT_CLASS_IDS else self.p_miss / 10.0
            if self.rng.random() < p:
                self.stats["dropped"] += 1
                continue
            kept.append(det)

        if self.fp_mode == "burst":
            if self._burst_left > 0 and self._burst_xy is not None:
                jx = self._burst_xy[0] + self.rng.uniform(-0.06, 0.06)
                jy = self._burst_xy[1] + self.rng.uniform(-0.06, 0.06)
                kept.append(Detection(
                    class_id=2,
                    confidence=self.rng.uniform(0.55, 0.90),
                    bbox=(320.0, 240.0, 380.0, 300.0),
                    world_xy=(jx, jy),
                ))
                self._burst_left -= 1
                self.stats["injected"] += 1
            elif self.p_fp > 0 and self.rng.random() < (self.p_fp / float(self.burst_len)):
                # 按 p_fp / burst_len 触发簇，使总注入假框期望数与 iid 模式完全相等
                self._burst_xy = self._random_fov_free_point(frame.pose)
                self._burst_left = self.burst_len - 1
                self.stats["bursts"] += 1
                kept.append(Detection(
                    class_id=2,
                    confidence=self.rng.uniform(0.55, 0.90),
                    bbox=(320.0, 240.0, 380.0, 300.0),
                    world_xy=self._burst_xy,
                ))
                self.stats["injected"] += 1
        elif self.p_fp > 0 and self.rng.random() < self.p_fp:
            x, y = self._random_free_point()
            kept.append(Detection(
                class_id=2,
                confidence=self.rng.uniform(0.50, 0.90),
                bbox=(320.0, 240.0, 380.0, 300.0),
                world_xy=(x, y),
            ))
            self.stats["injected"] += 1
        if self.projection_noise is not None:
            self._perturb_projection(frame, kept)
        return kept

    def _perturb_projection(self, frame, detections: list[Detection]) -> None:
        noise = self.projection_noise
        assert noise is not None
        if noise.sigma == 0.0 and noise.bias_xy == (0.0, 0.0):
            return

        # 每帧独立随机流，扰动采样不改变漏检和误检注入的随机流。
        rng = random.Random(f"{self.seed}:{frame.frame_id}")
        bx, by = noise.bias_xy
        for det in detections:
            if not det.is_defect:
                continue
            xy = det.world_xy
            if xy is None:
                xy = pixel_to_ground(self.camera, frame.pose, *det.center)
            if xy is not None:
                det.world_xy = (xy[0] + bx + rng.gauss(0.0, noise.sigma),
                                xy[1] + by + rng.gauss(0.0, noise.sigma))


class _ProjectionSensitivityPipeline(InspectionPipeline):
    """只在敏感性实验中保留新建复检任务的定位，便于独立统计幽灵建单。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.created_claims: list[tuple[float, float]] = []

    def process(self, frame):
        event, created = super().process(frame)
        self.created_claims.extend(self.scheduler._claims[id(task)] for task in created)
        return event, created


def collect(scene, pipe) -> dict[str, Any]:
    raw = scene.gridmap
    poses = [rec.pose for rec in pipe.records]
    collisions = 0
    length = 0.0
    min_clear = math.inf
    for i, (x, y, _yaw) in enumerate(poses):
        row, col = raw.world_to_grid(x, y)
        if not raw.in_bounds(row, col) or int(raw.grid[row, col]) != FREE:
            collisions += 1
        min_clear = min(min_clear, raw.nearest_obstacle_distance(x, y))
        if i:
            length += math.hypot(x - poses[i - 1][0], y - poses[i - 1][1])
    completed = pipe.completed
    created = sum(len(rec.created_tasks) for rec in pipe.records)
    visited = list(getattr(pipe.scheduler, "_visited", []))
    dedupe_r = float(pipe.scheduler.cfg.dedupe_radius)
    true_defects_found = sum(
        1
        for m in scene.defect_marks
        if any(math.hypot(m.x - vx, m.y - vy) <= dedupe_r for vx, vy in visited)
    )
    cancelled = int(pipe.scheduler.stats.get("tasks_cancelled", 0))
    expired = int(pipe.scheduler.stats.get("candidates_expired", 0))
    return {
        "steps": len(pipe.records),
        "converged": len(pipe.records) < pipe.max_steps and pipe.scheduler.queue_size == 0,
        "tasks_completed": len(completed),
        "inspection_completed": sum(t.reason == "inspection" for t in completed),
        "defect_completed": sum(t.reason == "defect_revisit" for t in completed),
        "true_defects_found": true_defects_found,
        "tasks_created": created,
        "tasks_cancelled": cancelled,
        "candidates_expired": expired,
        # 场景真值缺陷是 3 个，多出来的都是误检造成的重复/幽灵任务
        "spurious_tasks": max(0, created - true_defects_found),
        "collisions": collisions,
        "trajectory_length_m": round(length, 2),
        "min_clearance_m": round(min_clear, 3) if poses else float("nan"),
    }


def run_case(
    decision_cfg,
    pipeline_cfg,
    p_miss: float,
    p_fp: float,
    seed: int,
    max_steps: int,
    ledger: Path | None,
    confirm_frames: int = 1,
    conf_threshold: float | None = None,
    confirm_window: int = 0,
    use_belief: bool = False,
    max_consecutive_defects: int = 0,
    fp_mode: str = "iid",
    burst_len: int = 3,
    confirm_radius: float | None = None,
    projection_noise: ProjectionNoise | None = None,
) -> dict[str, Any]:
    scene = build_inspection_field()
    camera = CameraModel.from_dict(pipeline_cfg.get("camera"))
    base = SimulatedDetector(
        scene.marks, camera,
        max_range_m=float(cfg_get(pipeline_cfg, "detector.max_range_m", 6.0)),
        conf_jitter=CONF_JITTER,
        seed=seed,
    )
    det = NoisyDetector(
        base, scene.gridmap, p_miss, p_fp, seed=seed, fp_mode=fp_mode, burst_len=burst_len,
        projection_noise=projection_noise,
    )
    pipeline_type = InspectionPipeline if projection_noise is None else _ProjectionSensitivityPipeline
    pipe = pipeline_type.build(
        decision_cfg, pipeline_cfg, scene.gridmap, det,
        start_pose=scene.start_pose,
        inspect_points=scene.inspect_points,
        ledger_path=ledger,
    )
    pipe.scheduler.cfg.confirm_frames = int(confirm_frames)
    pipe.scheduler.cfg.confirm_window = int(confirm_window)
    if confirm_radius is not None:
        pipe.scheduler.cfg.confirm_radius = float(confirm_radius)
    pipe.scheduler.cfg.use_belief = bool(use_belief)
    pipe.scheduler.cfg.max_consecutive_defects = int(max_consecutive_defects)
    if conf_threshold is not None:
        pipe.scheduler.cfg.defect_confidence = float(conf_threshold)
    pipe.run(max_steps=max_steps)
    out = collect(scene, pipe)
    if isinstance(pipe, _ProjectionSensitivityPipeline):
        truths = [(mark.x, mark.y) for mark in scene.defect_marks]
        out.update(
            truth_defect_count=len(truths),
            ghost_tasks_created=sum(
                all(math.dist(claim, truth) > pipe.scheduler.cfg.dedupe_radius for truth in truths)
                for claim in pipe.created_claims
            ),
            footprint_collision_steps=pipe.summary()["collisions"],
        )
    out.update({
        "seed": int(seed),
        "fp_mode": fp_mode,
        "p_miss": p_miss,
        "p_fp": p_fp,
        "confirm_frames": int(confirm_frames),
        "confirm_window": int(confirm_window),
        "confirm_radius": float(pipe.scheduler.cfg.confirm_radius),
        "use_belief": bool(use_belief),
        "max_consecutive_defects": int(max_consecutive_defects),
        "conf_threshold": float(pipe.scheduler.cfg.defect_confidence),
        "detector_stats": det.stats,
    })
    return out


def _run_ablation(
    decision_cfg: dict,
    pipeline_cfg: dict,
    root: Path,
    tag: str,
    seeds: list[int],
    max_steps: int,
    burst_len: int,
) -> int:
    """比较不同确认策略在单帧误检和连续误检下的表现，输出 JSON、Markdown 和对比图。"""
    import statistics

    strategies = [
        dict(label="S0 旧基线 (K=1)", k=1, win=0, belief=False, quota=0),
        dict(label="S1 无界确认 (K=2, W=∞)", k=2, win=0, belief=False, quota=0),
        dict(label="S2 无界确认 (K=3, W=∞)", k=3, win=0, belief=False, quota=0),
        dict(label="S3 滑动窗确认 (K=3, W=10)", k=3, win=10, belief=False, quota=0),
        dict(label="S4 滑动窗+LogOdds消警+防饥饿 (K=3,W=10,Belief,Q=2)", k=3, win=10, belief=True, quota=2),
        dict(label="S5 四帧确认+LogOdds消警+防饥饿 (K=4,W=12,Belief,Q=2)", k=4, win=12, belief=True, quota=2),
        dict(label="S6 四帧确认+窄关联门限 (K=4,W=12,R=0.30m,Belief,Q=2)",
             k=4, win=12, belief=True, quota=2, radius=0.30),
    ]
    scenarios = [
        dict(sname="无噪声基线 (0/0)", mode="iid", p_miss=0.00, p_fp=0.00),
        dict(sname="实测噪声 i.i.d. (15%漏/15%误)", mode="iid", p_miss=0.15, p_fp=0.15),
        dict(sname="高压噪声 i.i.d. (30%漏/30%误)", mode="iid", p_miss=0.30, p_fp=0.30),
        dict(sname=f"驻留簇状误检 ({burst_len}连帧, 15%漏/15%误)", mode="burst", p_miss=0.15, p_fp=0.15),
        dict(sname=f"高压驻留误检 ({burst_len}连帧, 30%漏/30%误)", mode="burst", p_miss=0.30, p_fp=0.30),
    ]

    raw_runs: list[dict[str, Any]] = []
    agg_rows: list[dict[str, Any]] = []

    for sc in scenarios:
        for st in strategies:
            if sc["p_fp"] == 0.0 and st["label"].startswith(("S1", "S2", "S3")):
                continue
            per_seed = []
            for sd in seeds:
                res = run_case(
                    decision_cfg,
                    pipeline_cfg,
                    sc["p_miss"],
                    sc["p_fp"],
                    sd,
                    max_steps,
                    ledger=None,
                    confirm_frames=st["k"],
                    confirm_window=st["win"],
                    use_belief=st["belief"],
                    max_consecutive_defects=st["quota"],
                    fp_mode=sc["mode"],
                    burst_len=burst_len,
                    confirm_radius=st.get("radius", 0.0),
                )
                res["strategy"] = st["label"]
                res["scenario"] = sc["sname"]
                raw_runs.append(res)
                per_seed.append(res)

            n = len(per_seed)
            steps_list = [r["steps"] for r in per_seed]
            agg = {
                "scenario": sc["sname"],
                "fp_mode": sc["mode"],
                "p_miss": sc["p_miss"],
                "p_fp": sc["p_fp"],
                "strategy": st["label"],
                "n_seeds": n,
                "converge_rate": round(sum(1 for r in per_seed if r["converged"]) / n, 3),
                "steps_mean": round(statistics.mean(steps_list), 1),
                "steps_std": round(statistics.stdev(steps_list), 1) if n > 1 else 0.0,
                "insp_done_mean": round(statistics.mean(r["inspection_completed"] for r in per_seed), 2),
                "true_def_mean": round(statistics.mean(r["true_defects_found"] for r in per_seed), 2),
                "spurious_mean": round(statistics.mean(r["spurious_tasks"] for r in per_seed), 2),
                "cancelled_mean": round(statistics.mean(r["tasks_cancelled"] for r in per_seed), 2),
                "collisions_sum": sum(r["collisions"] for r in per_seed),
                "traj_mean": round(statistics.mean(r["trajectory_length_m"] for r in per_seed), 2),
            }
            agg_rows.append(agg)
            print(
                f"[ablation] {sc['sname']} | {st['label']} -> "
                f"conv={agg['converge_rate']*100:.0f}% steps={agg['steps_mean']}±{agg['steps_std']} "
                f"insp={agg['insp_done_mean']}/4 true_def={agg['true_def_mean']}/3 "
                f"ghost={agg['spurious_mean']} cancel={agg['cancelled_mean']} col={agg['collisions_sum']}"
            )

    json_path = root / f"noise_ablation_{tag}.json"
    save_json({"seeds": seeds, "max_steps": max_steps, "burst_len": burst_len,
               "summary": agg_rows, "runs": raw_runs}, json_path)

    md = [
        f"# 巡检闭环抗误检消融实验（{len(seeds)} seeds 均值，上限 {max_steps} 步）",
        "",
        f"- 随机种子：`{seeds}`；场景真值：常规巡检点 `4` 个 + 真值缺陷点 `3` 个（共 `7` 个目标任务）",
        "- 策略阶梯：",
        "  - **S0 旧基线 (`K=1`)**：单帧即建单；",
        "  - **S1/S2 无界确认 (`K=2/3, W=∞`)**：2026-11-02 旧实现，候选点跨全周期永久累加；",
        "  - **S3 滑动窗确认 (`K=3, W=10`)**：仅保留最近 10 帧（1.0 s）命中，消除跨时段生日悖论误累加；",
        "  - **S4 完整闭环抗噪 (`K=3, W=10 + 视锥 Log-Odds 负观测核销 + Q=2 防饥饿`)**：接近复检点途中若无遮挡视锥持续未见缺陷则主动销单，并保证常规巡检不被饿死。",
        "  - **S5 四帧确认 (`K=4, W=12`)**：沿用 S4 的核销与防饥饿策略，提高建单门槛，降低单次三帧误检触发复检的机会。",
        "  - **S6 四帧确认 + 窄关联门限 (`R=0.30 m`)**：仅缩小候选跨帧关联半径，沿用 S5 的建单后去重与核销规则。",
        "",
        "| 工况 | 策略 | 收敛率 | 步数 (mean±std) | 常规巡检 (/4) | 真缺陷复检 (/3) | 幽灵建单 | 主动销单 | 总碰撞 | 轨迹 (m) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for a in agg_rows:
        md.append(
            f"| {a['scenario']} | {a['strategy']} | {a['converge_rate']*100:.0f}% | "
            f"{a['steps_mean']:.1f}±{a['steps_std']:.1f} | {a['insp_done_mean']:.2f} | "
            f"{a['true_def_mean']:.2f} | {a['spurious_mean']:.2f} | {a['cancelled_mean']:.2f} | "
            f"{a['collisions_sum']} | {a['traj_mean']:.2f} |"
        )
    md_path = root / f"noise_ablation_{tag}.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")

    # 绘制对比柱状图
    try:
        if str(PROJECT_ROOT / "scripts") not in sys.path:
            sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
        import plot_utils

        cjk = plot_utils.setup_cjk_font()
        tr = plot_utils.make_tr(cjk)
        plots_dir = ensure_dir(root.parent / "plots")
        fig_path = plots_dir / f"noise_ablation_{tag}.png"

        focus_scenarios = [
            "实测噪声 i.i.d. (15%漏/15%误)",
            "高压噪声 i.i.d. (30%漏/30%误)",
            f"驻留簇状误检 ({burst_len}连帧, 15%漏/15%误)",
            f"高压驻留误检 ({burst_len}连帧, 30%漏/30%误)",
        ]
        short_sc = [
            tr("i.i.d. 15%", "i.i.d. 15%"),
            tr("i.i.d. 30%", "i.i.d. 30%"),
            tr("簇状驻留 15%", "Burst 15%"),
            tr("簇状驻留 30%", "Burst 30%"),
        ]
        strat_keys = [
            ("S2 无界确认 (K=3, W=∞)", tr("旧版 K=3 (无界)", "Old K=3 (Unbounded)"), "#ef4444"),
            ("S3 滑动窗确认 (K=3, W=10)", tr("滑动窗 K=3,W=10", "Sliding K=3,W=10"), "#f59e0b"),
            ("S4 滑动窗+LogOdds消警+防饥饿 (K=3,W=10,Belief,Q=2)", tr("滑动窗+视锥消警+防饥饿", "Window+Belief+Quota"), "#10b981"),
            ("S5 四帧确认+LogOdds消警+防饥饿 (K=4,W=12,Belief,Q=2)", tr("四帧确认+视锥消警+防饥饿", "Four Hits+Belief+Quota"), "#6366f1"),
            ("S6 四帧确认+窄关联门限 (K=4,W=12,R=0.30m,Belief,Q=2)", tr("四帧确认+0.30 m 关联", "Four Hits+0.30 m Gate"), "#0e7490"),
        ]
        lookup = {(a["scenario"], a["strategy"]): a for a in agg_rows}
        x = np.arange(len(focus_scenarios))
        width = 0.8 / len(strat_keys)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))
        for idx, (skey, slabel, color) in enumerate(strat_keys):
            offset = (idx - (len(strat_keys) - 1) / 2) * width
            means = [lookup[(sc_name, skey)]["steps_mean"] for sc_name in focus_scenarios]
            stds = [lookup[(sc_name, skey)]["steps_std"] for sc_name in focus_scenarios]
            ax1.bar(x + offset, means, width, yerr=stds, capsize=3,
                    label=slabel, color=color, alpha=0.9)

            net_ghost = [
                max(0.0, lookup[(sc_name, skey)]["spurious_mean"] - lookup[(sc_name, skey)]["cancelled_mean"])
                for sc_name in focus_scenarios
            ]
            ax2.bar(x + offset, net_ghost, width, label=slabel, color=color, alpha=0.9)

        clean_s0 = lookup[(scenarios[0]["sname"], strategies[0]["label"])]["steps_mean"]
        ax1.axhline(
            clean_s0, color="#2563eb", ls="--", lw=1.1,
            label=tr(f"本次 S0 无噪声均值 ({clean_s0:g} 步)",
                     f"Current clean S0 mean ({clean_s0:g} steps)"),
        )
        ax1.set_xticks(x)
        ax1.set_xticklabels(short_sc)
        ax1.set_ylabel(tr("闭环总步数（上限 3000）", "Closed-loop steps (cap 3000)"))
        ax1.set_title(tr("(a) 误检扰动下的闭环收敛步数", "(a) Steps to convergence under FP"))
        ax1.grid(axis="y", alpha=0.35)
        ax1.legend(fontsize=8.5)

        ax2.set_xticks(x)
        ax2.set_xticklabels(short_sc)
        ax2.set_ylabel(tr("未核销幽灵复检数（建单 - 主动销单）", "Uncancelled ghost tasks"))
        ax2.set_title(tr("(b) 残余有效幽灵任务数", "(b) Residual uncancelled ghost tasks"))
        ax2.grid(axis="y", alpha=0.35)
        ax2.legend(fontsize=8.5)

        fig.tight_layout()
        plot_utils.save_fig(fig, fig_path)
        print(f"[done] {fig_path}")
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] 绘图跳过: {exc}")

    print(f"[done] {json_path}")
    print(f"[done] {md_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="视觉误检/漏检对巡检闭环的影响")
    ap.add_argument("--max-steps", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--seeds", type=int, nargs="*", default=[7, 8, 9, 10, 11],
                    help="--ablation 模式使用的随机种子列表")
    ap.add_argument("--p-miss", type=float, nargs="*", default=None,
                    help="漏检率列表（省略则跑 clean / 仅漏检 / 仅误检 / 实测 / 加倍 五档）")
    ap.add_argument("--p-fp", type=float, nargs="*", default=None,
                    help="误检率列表（省略则与下面默认档位对应）")
    ap.add_argument("--confirm-frames", type=int, nargs="*", default=None,
                    help="连续确认帧数列表（省略则跑 1/2/3 三档）")
    ap.add_argument("--confirm-window", type=int, default=0,
                    help="滑动确认窗口帧数（0=无界）")
    ap.add_argument("--use-belief", action="store_true",
                    help="开启视锥 Log-Odds 负观测消警")
    ap.add_argument("--max-consecutive-defects", type=int, default=0,
                    help="防饥饿配额（0=不限）")
    ap.add_argument("--fp-mode", choices=["iid", "burst"], default="iid")
    ap.add_argument("--burst-len", type=int, default=3)
    ap.add_argument("--conf-threshold", type=float, nargs="*", default=None,
                    help="调度器缺陷置信度门限列表（省略则沿用 decision.yaml）")
    ap.add_argument("--ablation", action="store_true",
                    help="运行多 seed 抗误检机制消融与出图")
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args(argv)

    decision_cfg = load_config("decision")
    pipeline_cfg = load_config("pipeline")
    root = (Path(args.out_dir).resolve() if args.out_dir
            else resolve_path(cfg_get(pipeline_cfg, "paths.results_root", "../results")) / "noise")
    root = ensure_dir(root)
    tag = date_tag()

    if args.ablation:
        return _run_ablation(
            decision_cfg, pipeline_cfg, root, tag,
            seeds=list(args.seeds), max_steps=args.max_steps, burst_len=args.burst_len,
        )

    misses = args.p_miss if args.p_miss is not None else [0.0, 0.0, 0.15, 0.15, 0.30]
    fps = args.p_fp if args.p_fp is not None else [0.0, 0.15, 0.0, 0.15, 0.30]
    confirms = args.confirm_frames if args.confirm_frames is not None else [1, 2, 3]
    thresholds = args.conf_threshold if args.conf_threshold is not None else [None]

    rows = []
    for k in confirms:
        for t in thresholds:
            for p_miss, p_fp in zip(misses, fps):
                tname = "cfg" if t is None else f"{t:.2f}"
                ledger = root / f"ledger_{tag}_{p_miss:.2f}_{p_fp:.2f}_k{k}_t{tname}.jsonl"
                if ledger.exists():
                    ledger.unlink()
                row = run_case(
                    decision_cfg, pipeline_cfg, p_miss, p_fp, args.seed,
                    args.max_steps, ledger, confirm_frames=k, conf_threshold=t,
                    confirm_window=args.confirm_window, use_belief=args.use_belief,
                    max_consecutive_defects=args.max_consecutive_defects,
                    fp_mode=args.fp_mode, burst_len=args.burst_len,
                )
                rows.append(row)
                print(f"[case] k={k} w={args.confirm_window} belief={args.use_belief} "
                      f"t={tname} p_miss={p_miss:.2f} p_fp={p_fp:.2f} "
                      f"-> steps={row['steps']} done={row['tasks_completed']} "
                      f"(insp {row['inspection_completed']}/4, true_def {row['true_defects_found']}/3) "
                      f"created={row['tasks_created']} cancel={row['tasks_cancelled']} "
                      f"collisions={row['collisions']}")

    json_path = root / f"noise_{tag}.json"
    save_json({"cases": rows, "seed": args.seed, "max_steps": args.max_steps}, json_path)

    md = ["# 视觉误差传播：漏检/误检对巡检闭环的影响", "",
          "仿真检测器按测得 P/R 注入噪声（broken P/R≈0.85，normal≈0.99）；"
          "K = 连续确认帧数（1 = 无确认，旧行为）。", "",
          "| K | W | Belief | 门限 | p_miss | p_fp | 步数 | 完成 | 常规巡检 | 真缺陷 | 创建任务 | 幽灵任务 | 主动销单 | 碰撞 | 轨迹 m |",
          "| ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        md.append(f"| {r['confirm_frames']} | {r['confirm_window']} | "
                  f"{'Y' if r['use_belief'] else 'N'} | {r['conf_threshold']:.2f} | "
                  f"{r['p_miss']:.2f} | {r['p_fp']:.2f} | {r['steps']} | {r['tasks_completed']} | "
                  f"{r['inspection_completed']} | {r['true_defects_found']} | "
                  f"{r['tasks_created']} | {r['spurious_tasks']} | {r['tasks_cancelled']} | "
                  f"{r['collisions']} | {r['trajectory_length_m']} |")
    md_path = root / f"noise_{tag}.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[done] {json_path}")
    print(f"[done] {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
