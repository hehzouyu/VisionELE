"""Run the 3 minimal development scenarios comparing B3, frozen B4, SBR, and
SBR parameter-mismatch stress variants. Outputs ONLY to Demos/results/sequential_belief_dev/.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from copy import deepcopy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.decision.astar import AStarConfig
from src.decision.dwa import DWAConfig
from src.decision.planner import Planner, PlannerConfig
from src.decision.scheduler import SchedulerConfig
from src.integration.detection_cache import CacheReplay, CachedFrame, DetectionCache, observation_id
from src.integration.paired_dispatch import (
    ExperimentPipeline,
    ExperimentScheduler,
    digest,
    draw,
    grid_for,
)
from src.integration.pipeline import SimRobot
from src.integration.schema import Detection, DetectionEvent


class SensorCadenceScheduler(ExperimentScheduler):
    """For fixed-station simulation streams, only expose negative observations on
    steps where the simulated sensor actually produced a frame."""

    def __init__(self, config, grid, stream, period, enabled, observation_steps: set[int]):
        super().__init__(config, grid, stream, period, enabled)
        self._observation_steps = observation_steps

    def submit(self, event, current_pose=None, is_in_fov=None, observation_station=None):
        if not self.enabled:
            return []
        if is_in_fov is None:
            is_obs_step = int(event.frame_id) in self._observation_steps
            is_in_fov = (lambda x, y, flag=is_obs_step: flag)
        return super().submit(
            event,
            current_pose=current_pose,
            is_in_fov=is_in_fov,
            observation_station=observation_station,
        )


def build_dev_scenario(cfg: dict, scenario: str, seed: int) -> tuple[dict, dict, dict]:
    """Build deterministic shared public/private inputs and map/budget overrides for one dev scenario."""
    mission = cfg["mission"]
    spec = deepcopy(cfg["map"])
    nframes = mission["observation_frames"]
    obs_period = mission["observation_period_steps"]
    first_frame = mission["first_frame"]
    dt = mission["dt_s"]
    overrides: dict = {}

    if scenario == "dev1_correlated_bg_fp":
        # 2 true defects persisting across horizon + 1 repeating correlated background FP (5 consecutive frames)
        truths = [
            {"id": "object-0", "position": [3.25, 2.75], "class_id": 2, "first_opportunity_s": first_frame * dt},
            {"id": "object-1", "position": [7.25, 3.75], "class_id": 1, "first_opportunity_s": first_frame * dt},
        ]
        bg_center = [2.75, 5.75]
        observed = []
        for k in range(nframes):
            dets, orig = [], []
            for i, item in enumerate(truths):
                if draw(scenario, seed, k, i, "miss") < 0.18:
                    continue
                xy = [
                    item["position"][d] + 0.14 * (2 * draw(scenario, seed, k, i, f"xy_{d}") - 1)
                    for d in range(2)
                ]
                score = 0.78 + 0.14 * (2 * draw(scenario, seed, k, i, "score") - 1)
                dets.append((item["class_id"], score, xy))
                orig.append(item["id"])
            # Consecutive correlated background FP on frames k=0..4 (same viewpoint, tiny drift)
            if 0 <= k < 5:
                fp_xy = [
                    bg_center[0] + 0.03 * k + 0.02 * (2 * draw(scenario, seed, k, "bg", "x") - 1),
                    bg_center[1] - 0.02 * k + 0.02 * (2 * draw(scenario, seed, k, "bg", "y") - 1),
                ]
                fp_score = 0.65 + 0.08 * (2 * draw(scenario, seed, k, "bg", "score") - 1)
                dets.append((2, fp_score, fp_xy))
                orig.append("bg_fp-0")
            step = first_frame + k * obs_period
            public_dets = [
                Detection(c, min(0.995, max(0.01, s)), (300, 220, 340, 260), world_xy=tuple(p)).to_dict()
                for c, s, p in dets
            ]
            observed.append((step, public_dets, orig))

    elif scenario == "dev2_loc_error_boundary":
        # True defects have localization error strictly in [0.735, 0.916] m (truth radius remains 0.72 m),
        # plus a separate pure background FP burst.
        truths = [
            {"id": "object-0", "position": [3.25, 2.75], "class_id": 2, "first_opportunity_s": first_frame * dt},
            {"id": "object-1", "position": [7.25, 3.75], "class_id": 1, "first_opportunity_s": first_frame * dt},
        ]
        bg_center = [2.75, 5.75]
        bias_dir = (0.8, 0.6)  # unit vector
        observed = []
        for k in range(nframes):
            dets, orig = [], []
            for i, item in enumerate(truths):
                if draw(scenario, seed, k, i, "miss") < 0.15:
                    continue
                # Radial localization error strictly in [0.735, 0.916] m
                err_mag = 0.735 + (0.916 - 0.735) * draw(scenario, seed, k, i, "err_mag")
                ang_jitter = 0.18 * (2 * draw(scenario, seed, k, i, "ang") - 1)
                ang = math.atan2(bias_dir[1], bias_dir[0]) + ang_jitter
                xy = [
                    item["position"][0] + err_mag * math.cos(ang),
                    item["position"][1] + err_mag * math.sin(ang),
                ]
                score = 0.80 + 0.12 * (2 * draw(scenario, seed, k, i, "score") - 1)
                dets.append((item["class_id"], score, xy))
                orig.append(item["id"])
            if 1 <= k < 6:
                fp_xy = [
                    bg_center[0] + 0.03 * (k - 1) + 0.02 * (2 * draw(scenario, seed, k, "bg", "x") - 1),
                    bg_center[1] - 0.02 * (k - 1) + 0.02 * (2 * draw(scenario, seed, k, "bg", "y") - 1),
                ]
                fp_score = 0.66 + 0.07 * (2 * draw(scenario, seed, k, "bg", "score") - 1)
                dets.append((1, fp_score, fp_xy))
                orig.append("bg_fp-0")
            step = first_frame + k * obs_period
            public_dets = [
                Detection(c, min(0.995, max(0.01, s)), (300, 220, 340, 260), world_xy=tuple(p)).to_dict()
                for c, s, p in dets
            ]
            observed.append((step, public_dets, orig))

    elif scenario == "dev3_equal_dist_obs_quality":
        # Symmetric open corridor: two targets at IDENTICAL distance from initial_pose (1.25, 3.75)
        # and symmetric relative to inspection anchor (8.75, 3.75).
        # Both are observed on the same initial frames so both are simultaneously in the dispatch queue:
        # object-0 (upper, high observation quality: high confidence 0.93, tiny jitter 0.02 m)
        # object-1 (lower, degraded observation quality: lower confidence 0.60, larger jitter 0.25 m)
        spec["interior_obstacles"] = []
        spec["initial_pose"] = [1.25, 3.75, 0.0]
        spec["inspection_points"] = [[8.75, 3.75]]
        overrides["path_budget"] = 10.0
        truths = [
            {"id": "object-0", "position": [5.25, 5.75], "class_id": 2, "first_opportunity_s": first_frame * dt,
             "quality": "high_certainty"},
            {"id": "object-1", "position": [5.25, 1.75], "class_id": 2, "first_opportunity_s": first_frame * dt,
             "quality": "uncertain_degraded"},
        ]
        observed = []
        for k in range(nframes):
            dets, orig = [], []
            if k < 8:
                # object-0: high confidence (0.95), tiny jitter (0.02 m) -> high certainty
                xy0 = [
                    truths[0]["position"][d] + 0.02 * (2 * draw(scenario, seed, k, 0, f"xy_{d}") - 1)
                    for d in range(2)
                ]
                score0 = 0.95 + 0.02 * (2 * draw(scenario, seed, k, 0, "score") - 1)
                dets.append((2, score0, xy0))
                orig.append("object-0")
                # object-1: moderate confidence (0.70), larger jitter (0.25 m) -> confirms simultaneously but higher uncertainty
                xy1 = [
                    truths[1]["position"][d] + 0.25 * (2 * draw(scenario, seed, k, 1, f"xy_{d}") - 1)
                    for d in range(2)
                ]
                score1 = 0.70 + 0.02 * (2 * draw(scenario, seed, k, 1, "score") - 1)
                dets.append((2, score1, xy1))
                orig.append("object-1")
            step = first_frame + k * obs_period
            public_dets = [
                Detection(c, min(0.995, max(0.01, s)), (300, 220, 340, 260), world_xy=tuple(p)).to_dict()
                for c, s, p in dets
            ]
            observed.append((step, public_dets, orig))
    else:
        raise ValueError(f"unknown scenario: {scenario}")

    grid = grid_for(spec)
    rows = [{"frame_id": step, "detections": dets} for step, dets, _ in observed]
    public = {
        "id": f"{scenario}-{seed}",
        "map_hash": digest(grid.grid.tolist()),
        "scenario": scenario,
        "seed": seed,
        "frames": rows,
    }
    private = {
        "truth": truths,
        "observation_provenance": {str(step): orig for step, _, orig in observed},
        "observation_detections": {str(step): dets for step, dets, _ in observed},
    }
    return public, private, {"map": spec, "overrides": overrides}


def make_method_scheduler_cfg(cfg: dict, method: str, overrides: dict) -> dict:
    if method in {"B0", "B3", "B4"}:
        sc = deepcopy(cfg["baseline_scheduler"])
        sc["utility"]["risk_by_class"] = {int(k): v for k, v in sc["utility"]["risk_by_class"].items()}
        if method == "B0":
            sc["confirmation_mode"] = "legacy_k_confirm"
            sc["policy"] = "fifo"
        elif method == "B3":
            sc["confirmation_mode"] = "target_lifecycle"
            sc["policy"] = "nearest"
        elif method == "B4":
            sc["confirmation_mode"] = "target_lifecycle"
            sc["policy"] = "utility"
        if "path_budget" in overrides:
            sc["utility"]["path_budget"] = overrides["path_budget"]
        return sc

    # SBR nominal or stress variant
    sc = deepcopy(cfg["baseline_scheduler"])
    sc["utility"]["risk_by_class"] = {int(k): v for k, v in sc["utility"]["risk_by_class"].items()}
    sc["confirmation_mode"] = "sequential_belief"
    sc["policy"] = "sequential_risk"
    sc["sequential_belief"] = deepcopy(cfg["sbr_nominal"]["sequential_belief"])
    sc["sequential_risk"] = deepcopy(cfg["sbr_nominal"]["sequential_risk"])
    if method != "SBR_nominal":
        variant = cfg["sbr_stress_variants"][method]
        for section, updates in variant.items():
            sc[section].update(updates)
    if "path_budget" in overrides:
        sc["sequential_risk"]["path_budget"] = overrides["path_budget"]
    return sc


def run_one(cfg: dict, public: dict, spec_info: dict, method: str) -> list[dict]:
    mission = cfg["mission"]
    spec = spec_info["map"]
    grid = grid_for(spec)
    dt = mission["dt_s"]
    raw_by_step = {row["frame_id"]: row["detections"] for row in public["frames"]}
    obs_steps = set(raw_by_step.keys())
    media = public["id"]
    frames = []
    for step in range(1, mission["max_steps"] + 1):
        event = DetectionEvent(
            observation_id("simulation", "sequential_belief_dev", media, step),
            step,
            None,
            [Detection.from_dict(d) for d in raw_by_step.get(step, [])],
            step * dt,
        )
        frames.append(CachedFrame(media, event, observation_station="simulated_fixed_network"))
    cache = DetectionCache("simulation", "sequential_belief_dev", "dev", {"scenario": public["scenario"]}, frames)
    replay = CacheReplay(cache, media)
    sc = make_method_scheduler_cfg(cfg, method, spec_info["overrides"])
    planner = Planner(
        grid,
        astar_cfg=AStarConfig(connectivity=mission["astar_connectivity"]),
        dwa_cfg=DWAConfig(
            dt=dt,
            robot_radius=mission["robot_radius_m"],
            v_max=mission["v_max_mps"],
            w_max=mission["w_max_radps"],
            w_min=-mission["w_max_radps"],
        ),
        planner_cfg=PlannerConfig(
            goal_tolerance=mission["goal_tolerance_m"],
            safety_margin=mission["safety_margin_m"],
        ),
    )
    scheduler = SensorCadenceScheduler(
        SchedulerConfig.from_dict(sc),
        grid,
        replay.stream_id,
        mission["dispatch_period_steps"],
        enabled=(method != "B0"),
        observation_steps=obs_steps,
    )
    pipeline = ExperimentPipeline(
        grid,
        planner=planner,
        scheduler=scheduler,
        robot=SimRobot(*spec["initial_pose"]),
        inspect_points=spec["inspection_points"],
        dt=dt,
        goal_tolerance=mission["goal_tolerance_m"],
        replay=replay,
    )
    pipeline.journal.append({
        "type": "run_start",
        "step": 0,
        "method": method,
        "initial_pose": spec["initial_pose"],
        "scheduler": sc,
    })
    grace = 0
    last_obs = public["frames"][-1]["frame_id"]
    stop = "mission_step_limit"
    for step in range(1, mission["max_steps"] + 1):
        scheduler.step = step
        record = pipeline.tick()
        pipeline.journal.append({
            "type": "trajectory",
            "step": step,
            "time_s": step * dt,
            "pose": record.pose,
            "task": record.task.to_dict() if record.task else None,
        })
        idle = record.task is None and not record.created_tasks and step >= last_obs
        grace = grace + 1 if idle else 0
        if grace >= mission["idle_grace_steps"]:
            stop = "idle_after_observation_horizon"
            break
    if stop == "mission_step_limit":
        scheduler.timeout_pending_tasks(stop)
        pipeline._flush_lifecycle_log()
    pipeline.journal.append({
        "type": "run_end",
        "step": step,
        "stop_reason": stop,
        "time_s": step * dt,
        "pending_tasks": scheduler.queue_size,
    })
    return pipeline.journal


def evaluate_journal(cfg: dict, journal: list[dict], private: dict, baseline_path_m: float) -> dict:
    """Evaluate using FROZEN truth_match_radius_m=0.72 and separate true-source-loc-exceeded vs pure-bg-ghost."""
    truth = private["truth"]
    truth_by_id = {t["id"]: t for t in truth}
    radius = cfg["truth_match_radius_m"]

    # Build provenance map: (observation_id) -> origin_id
    prov_by_obs_id: dict[str, str] = {}
    for step_str, origins in private["observation_provenance"].items():
        for idx, orig in enumerate(origins):
            prov_by_obs_id[f"{step_str}:{idx}"] = orig

    # Track provenance for each track_id from observation events using (step, det_idx)
    dt = cfg["mission"]["dt_s"]
    track_origins: dict[str, list[str]] = {}
    for row in journal:
        if row.get("type") == "target_lifecycle" and row.get("kind") == "observation":
            tid = row.get("track_id")
            obs_id = str(row.get("observation_id") or "")
            time_s = row.get("time_s")
            if time_s is not None and ":" in obs_id:
                step_key = str(int(round(float(time_s) / dt)))
                det_idx = obs_id.rsplit(":", 1)[-1]
                key = f"{step_key}:{det_idx}"
                if key in prov_by_obs_id:
                    track_origins.setdefault(tid, []).append(prov_by_obs_id[key])

    def dominant_origin(track_id: str | None) -> str | None:
        if not track_id or track_id not in track_origins:
            return None
        counts: dict[str, int] = {}
        for o in track_origins[track_id]:
            counts[o] = counts.get(o, 0) + 1
        return max(counts, key=lambda k: (counts[k], k))

    def match_truth(pos: list[float], cls: int) -> tuple[str | None, float]:
        hits = [(math.dist(pos, t["position"]), t["id"]) for t in truth if cls == t["class_id"]]
        d, key = min(hits, default=(math.inf, None))
        return (key if d <= radius else None), d

    prev_xy = None
    total_path = 0.0
    task_info: dict[str, dict] = {}
    true_completed_ids: set[str] = set()
    ghost_created = ghost_started = ghost_completed = 0
    loc_exceeded_created = loc_exceeded_started = loc_exceeded_completed = 0
    pure_bg_created = pure_bg_started = pure_bg_completed = 0
    loc_errors: list[float] = []
    dispatched_order: list[str] = []
    dispatched_added_path_m = 0.0
    selected_risks: list[float] = []
    selected_risk_reductions: list[float] = []
    last_selected_added_by_task: dict[str, float] = {}

    # Pre-collect selected additional_path_m per task from revisit_dispatch logs
    # (revisit_dispatch is flushed after target_lifecycle in the same tick)
    selected_added_by_task: dict[str, float] = {}
    for row in journal:
        if row.get("type") == "revisit_dispatch":
            idx = row.get("selected_candidate_index")
            if idx is not None:
                cand = row["candidates"][idx]
                if cand.get("task_id") and cand.get("additional_path_m") is not None:
                    selected_added_by_task.setdefault(cand["task_id"], float(cand["additional_path_m"]))

    for row in journal:
        rtype = row.get("type")
        if rtype == "run_start":
            prev_xy = row["initial_pose"][:2]
        elif rtype == "trajectory":
            total_path += math.dist(prev_xy, row["pose"][:2])
            prev_xy = row["pose"][:2]
        elif rtype == "revisit_dispatch":
            idx = row.get("selected_candidate_index")
            if idx is not None:
                cand = row["candidates"][idx]
                if "pre_revisit_risk" in cand:
                    selected_risks.append(float(cand["pre_revisit_risk"]))
                    selected_risk_reductions.append(float(cand["expected_risk_reduction"]))
        elif rtype == "target_lifecycle":
            kind = row.get("kind")
            if kind == "task_created":
                tid = row["task_id"]
                matched_id, dist_to_nearest_same_cls = match_truth(row["position"], row["class_id"])
                orig = dominant_origin(row.get("track_id"))
                is_true_source = orig is not None and orig.startswith("object-")
                if is_true_source and orig in truth_by_id:
                    loc_err = math.dist(row["position"], truth_by_id[orig]["position"])
                    loc_errors.append(loc_err)
                else:
                    loc_err = None
                is_ghost = matched_id is None
                is_loc_exceeded = is_ghost and is_true_source
                is_pure_bg = is_ghost and not is_true_source
                task_info[tid] = {
                    "matched_id": matched_id,
                    "origin": orig,
                    "is_ghost": is_ghost,
                    "is_loc_exceeded": is_loc_exceeded,
                    "is_pure_bg": is_pure_bg,
                    "loc_err": loc_err,
                }
                if is_ghost:
                    ghost_created += 1
                if is_loc_exceeded:
                    loc_exceeded_created += 1
                if is_pure_bg:
                    pure_bg_created += 1
            elif kind == "task_started":
                info = task_info.get(row["task_id"])
                if info:
                    dispatched_order.append(info["origin"] or info["matched_id"] or "unknown")
                    dispatched_added_path_m += selected_added_by_task.get(row["task_id"], 0.0)
                    if info["is_ghost"]:
                        ghost_started += 1
                    if info["is_loc_exceeded"]:
                        loc_exceeded_started += 1
                    if info["is_pure_bg"]:
                        pure_bg_started += 1
            elif kind == "task_completed":
                info = task_info.get(row["task_id"])
                if info:
                    if info["matched_id"] is not None:
                        true_completed_ids.add(info["matched_id"])
                    if info["is_ghost"]:
                        ghost_completed += 1
                    if info["is_loc_exceeded"]:
                        loc_exceeded_completed += 1
                    if info["is_pure_bg"]:
                        pure_bg_completed += 1

    # Compute terminal misjudgment risk proxy on created/dispatched tasks:
    # 1.0 per pure background ghost started + 2.0 per missed true defect (using same C_fp=1, C_fn=2)
    missed_true = len(truth) - len(true_completed_ids)
    realized_misjudgment_risk = 1.0 * pure_bg_started + 2.0 * missed_true

    return {
        "truth_count": len(truth),
        "true_revisit_completed": len(true_completed_ids),
        "true_revisit_rate": round(len(true_completed_ids) / len(truth), 4),
        "ghost_created": ghost_created,
        "ghost_started": ghost_started,
        "ghost_completed": ghost_completed,
        "true_source_loc_exceeded_created": loc_exceeded_created,
        "true_source_loc_exceeded_started": loc_exceeded_started,
        "true_source_loc_exceeded_completed": loc_exceeded_completed,
        "pure_bg_ghost_created": pure_bg_created,
        "pure_bg_ghost_started": pure_bg_started,
        "pure_bg_ghost_completed": pure_bg_completed,
        "total_path_m": round(total_path, 3),
        "added_path_m": round(dispatched_added_path_m, 3),
        "mean_loc_error_m": round(sum(loc_errors) / len(loc_errors), 4) if loc_errors else None,
        "max_loc_error_m": round(max(loc_errors), 4) if loc_errors else None,
        "realized_misjudgment_risk": round(realized_misjudgment_risk, 3),
        "mean_expected_risk_reduction": round(sum(selected_risk_reductions) / len(selected_risk_reductions), 4)
        if selected_risk_reductions else None,
        "first_dispatched_origin": dispatched_order[0] if dispatched_order else None,
        "dispatched_order": ",".join(dispatched_order),
    }


def main():
    cfg_path = ROOT / "configs" / "sequential_belief_dev.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    out_dir = (ROOT / cfg["output_dir"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    scenarios = [
        "dev1_correlated_bg_fp",
        "dev2_loc_error_boundary",
        "dev3_equal_dist_obs_quality",
    ]
    methods = [
        "B3",
        "B4",
        "SBR_nominal",
        "SBR_mismatch_overconf",
        "SBR_mismatch_underconf",
        "SBR_mismatch_high_sigma",
        "SBR_mismatch_weak_corr",
    ]

    all_rows = []
    for scenario in scenarios:
        for seed in cfg["development_seeds"]:
            public, private, spec_info = build_dev_scenario(cfg, scenario, seed)
            # B0 baseline path (inspection only, no revisits)
            b0_journal = run_one(cfg, public, spec_info, "B0")
            b0_path = 0.0
            prev = None
            for r in b0_journal:
                if r.get("type") == "run_start":
                    prev = r["initial_pose"][:2]
                elif r.get("type") == "trajectory":
                    b0_path += math.dist(prev, r["pose"][:2])
                    prev = r["pose"][:2]

            for method in methods:
                journal = run_one(cfg, public, spec_info, method)
                metrics = evaluate_journal(cfg, journal, private, b0_path)
                row = {"scenario": scenario, "seed": seed, "method": method, **metrics}
                all_rows.append(row)

    # Write per-run CSV
    csv_path = out_dir / "dev_runs.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    # Aggregate summary by (scenario, method)
    summary = {}
    for scenario in scenarios:
        summary[scenario] = {}
        for method in methods:
            subset = [r for r in all_rows if r["scenario"] == scenario and r["method"] == method]
            n = len(subset)
            loc_errs = [r["mean_loc_error_m"] for r in subset if r["mean_loc_error_m"] is not None]
            summary[scenario][method] = {
                "runs": n,
                "true_revisit_completed_mean": round(sum(r["true_revisit_completed"] for r in subset) / n, 3),
                "true_revisit_rate_mean": round(sum(r["true_revisit_rate"] for r in subset) / n, 4),
                "ghost_created_mean": round(sum(r["ghost_created"] for r in subset) / n, 3),
                "ghost_started_mean": round(sum(r["ghost_started"] for r in subset) / n, 3),
                "ghost_completed_mean": round(sum(r["ghost_completed"] for r in subset) / n, 3),
                "true_source_loc_exceeded_created_mean": round(sum(r["true_source_loc_exceeded_created"] for r in subset) / n, 3),
                "true_source_loc_exceeded_completed_mean": round(sum(r["true_source_loc_exceeded_completed"] for r in subset) / n, 3),
                "pure_bg_ghost_created_mean": round(sum(r["pure_bg_ghost_created"] for r in subset) / n, 3),
                "pure_bg_ghost_started_mean": round(sum(r["pure_bg_ghost_started"] for r in subset) / n, 3),
                "pure_bg_ghost_completed_mean": round(sum(r["pure_bg_ghost_completed"] for r in subset) / n, 3),
                "added_path_m_mean": round(sum(r["added_path_m"] for r in subset) / n, 3),
                "mean_loc_error_m": round(sum(loc_errs) / len(loc_errs), 4) if loc_errs else None,
                "realized_misjudgment_risk_mean": round(sum(r["realized_misjudgment_risk"] for r in subset) / n, 3),
                "first_dispatched_origins": [r["first_dispatched_origin"] for r in subset],
            }

    summary_path = out_dir / "dev_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
