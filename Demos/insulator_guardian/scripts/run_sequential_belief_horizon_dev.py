"""Run the 4 minimal development scenarios comparing B3, frozen B4, single-step SBR,
and finite-horizon exact SBR (H=3, K<=6), using the EXACT unchanged observation model
parameters and stress variants from configs/sequential_belief_dev.yaml.

Outputs ONLY to Demos/results/sequential_belief_horizon_dev/.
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

from scripts.run_sequential_belief_dev import (
    SensorCadenceScheduler,
    build_dev_scenario as build_base_dev_scenario,
    evaluate_journal as base_evaluate_journal,
)
from src.decision.astar import AStarConfig
from src.decision.dwa import DWAConfig
from src.decision.planner import Planner, PlannerConfig
from src.decision.scheduler import SchedulerConfig
from src.integration.detection_cache import CacheReplay, CachedFrame, DetectionCache, observation_id
from src.integration.paired_dispatch import ExperimentPipeline, digest, draw, grid_for
from src.integration.pipeline import SimRobot
from src.integration.schema import Detection, DetectionEvent


def build_scenario(cfg: dict, scenario: str, seed: int) -> tuple[dict, dict, dict]:
    if scenario != "dev4_opportunity_cost":
        return build_base_dev_scenario(cfg, scenario, seed)

    # dev4_opportunity_cost: 1 far high-uncertainty target vs 2 near corridor targets under tight path budget
    mission = cfg["mission"]
    spec = deepcopy(cfg["map"])
    spec["interior_obstacles"] = []
    spec["initial_pose"] = [1.25, 1.75, 0.0]
    spec["inspection_points"] = [[8.75, 1.75]]
    nframes = mission["observation_frames"]
    obs_period = mission["observation_period_steps"]
    first_frame = mission["first_frame"]
    dt = mission["dt_s"]
    overrides = {"path_budget": 6.5}

    truths = [
        {"id": "object-far", "position": [5.25, 6.25], "class_id": 2, "first_opportunity_s": first_frame * dt,
         "role": "far_high_uncertainty"},
        {"id": "object-near-0", "position": [3.25, 2.50], "class_id": 2, "first_opportunity_s": first_frame * dt,
         "role": "near_corridor"},
        {"id": "object-near-1", "position": [6.75, 2.50], "class_id": 1, "first_opportunity_s": first_frame * dt,
         "role": "near_corridor"},
    ]
    observed = []
    for k in range(nframes):
        dets, orig = [], []
        if k < 10:
            # object-far: lower score (0.68) & larger jitter (0.24 m) -> larger single-step delta_R
            xy_f = [
                truths[0]["position"][d] + 0.24 * (2 * draw(scenario, seed, k, 0, f"xy_{d}") - 1)
                for d in range(2)
            ]
            score_f = 0.68 + 0.03 * (2 * draw(scenario, seed, k, 0, "score") - 1)
            dets.append((2, score_f, xy_f))
            orig.append("object-far")

            # object-near-0 and object-near-1: higher score (0.78) & moderate jitter (0.12 m)
            for idx in (1, 2):
                xy_n = [
                    truths[idx]["position"][d] + 0.12 * (2 * draw(scenario, seed, k, idx, f"xy_{d}") - 1)
                    for d in range(2)
                ]
                score_n = 0.78 + 0.03 * (2 * draw(scenario, seed, k, idx, "score") - 1)
                dets.append((truths[idx]["class_id"], score_n, xy_n))
                orig.append(truths[idx]["id"])
        step = first_frame + k * obs_period
        public_dets = [
            Detection(c, min(0.995, max(0.01, s)), (300, 220, 340, 260), world_xy=tuple(p)).to_dict()
            for c, s, p in dets
        ]
        observed.append((step, public_dets, orig))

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


def make_scheduler_cfg(cfg: dict, method: str, overrides: dict) -> dict:
    sc = deepcopy(cfg["baseline_scheduler"])
    sc["utility"]["risk_by_class"] = {int(k): v for k, v in sc["utility"]["risk_by_class"].items()}
    if method == "B0":
        sc["confirmation_mode"] = "legacy_k_confirm"
        sc["policy"] = "fifo"
        return sc
    if method == "B3":
        sc["confirmation_mode"] = "target_lifecycle"
        sc["policy"] = "nearest"
        if "path_budget" in overrides:
            sc["utility"]["path_budget"] = overrides["path_budget"]
        return sc
    if method == "B4":
        sc["confirmation_mode"] = "target_lifecycle"
        sc["policy"] = "utility"
        if "path_budget" in overrides:
            sc["utility"]["path_budget"] = overrides["path_budget"]
        return sc

    # Either 1-step SBR (SBR_1step_*) or Horizon SBR (SBR_horizon_*) with EXACT unchanged params
    is_horizon = method.startswith("SBR_horizon_")
    variant_suffix = method.replace("SBR_horizon_", "").replace("SBR_1step_", "")
    sc["confirmation_mode"] = "sequential_belief"
    sc["policy"] = "sequential_horizon" if is_horizon else "sequential_risk"
    sc["sequential_belief"] = deepcopy(cfg["sbr_nominal"]["sequential_belief"])
    risk_base = deepcopy(cfg["sbr_nominal"]["sequential_risk"])
    if variant_suffix != "nominal":
        vkey = f"SBR_{variant_suffix}"
        for section, updates in cfg["sbr_stress_variants"][vkey].items():
            if section == "sequential_belief":
                sc["sequential_belief"].update(updates)
            elif section == "sequential_risk":
                risk_base.update(updates)
    if "path_budget" in overrides:
        risk_base["path_budget"] = overrides["path_budget"]

    if is_horizon:
        sc["sequential_horizon"] = {
            **risk_base,
            "horizon": 3,
            "max_targets": 6,
            "max_viewpoints_per_target": 2,
        }
    else:
        sc["sequential_risk"] = risk_base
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
            observation_id("simulation", "sequential_belief_horizon_dev", media, step),
            step,
            None,
            [Detection.from_dict(d) for d in raw_by_step.get(step, [])],
            step * dt,
        )
        frames.append(CachedFrame(media, event, observation_station="simulated_fixed_network"))
    cache = DetectionCache("simulation", "sequential_belief_horizon_dev", "dev", {"scenario": public["scenario"]}, frames)
    replay = CacheReplay(cache, media)
    sc = make_scheduler_cfg(cfg, method, spec_info["overrides"])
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


def evaluate_horizon_journal(cfg: dict, journal: list[dict], private: dict, b0_path: float) -> dict:
    m = base_evaluate_journal(cfg, journal, private, b0_path)
    plan_times = []
    final_expected_bayes_risk = None
    planned_sequences = []
    for row in journal:
        if row.get("type") == "revisit_dispatch":
            if "planning_time_ms" in row:
                plan_times.append(float(row["planning_time_ms"]))
            if "expected_terminal_bayes_risk" in row:
                final_expected_bayes_risk = float(row["expected_terminal_bayes_risk"])
            if row.get("selected_sequence"):
                planned_sequences.append(len(row["selected_sequence"]))
    m["final_expected_bayes_risk"] = round(final_expected_bayes_risk, 4) if final_expected_bayes_risk is not None else None
    m["mean_planning_time_ms"] = round(sum(plan_times) / len(plan_times), 4) if plan_times else None
    m["max_planning_time_ms"] = round(max(plan_times), 4) if plan_times else None
    m["max_planned_seq_len"] = max(planned_sequences) if planned_sequences else 0
    return m


def main():
    cfg_path = ROOT / "configs" / "sequential_belief_dev.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    out_dir = (ROOT / "../results/sequential_belief_horizon_dev").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    scenarios = [
        "dev1_correlated_bg_fp",
        "dev2_loc_error_boundary",
        "dev3_equal_dist_obs_quality",
        "dev4_opportunity_cost",
    ]
    variants = [
        "nominal",
        "mismatch_overconf",
        "mismatch_underconf",
        "mismatch_high_sigma",
        "mismatch_weak_corr",
    ]
    methods = (
        ["B3", "B4"]
        + [f"SBR_1step_{v}" for v in variants]
        + [f"SBR_horizon_{v}" for v in variants]
    )

    all_rows = []
    for scenario in scenarios:
        for seed in cfg["development_seeds"]:
            public, private, spec_info = build_scenario(cfg, scenario, seed)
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
                metrics = evaluate_horizon_journal(cfg, journal, private, b0_path)
                all_rows.append({"scenario": scenario, "seed": seed, "method": method, **metrics})

    csv_path = out_dir / "horizon_dev_runs.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    summary = {}
    for scenario in scenarios:
        summary[scenario] = {}
        for method in methods:
            sub = [r for r in all_rows if r["scenario"] == scenario and r["method"] == method]
            n = len(sub)
            ptimes = [r["mean_planning_time_ms"] for r in sub if r["mean_planning_time_ms"] is not None]
            exp_risks = [r["final_expected_bayes_risk"] for r in sub if r["final_expected_bayes_risk"] is not None]
            summary[scenario][method] = {
                "runs": n,
                "true_revisit_rate": round(sum(r["true_revisit_rate"] for r in sub) / n, 4),
                "true_revisit_completed": round(sum(r["true_revisit_completed"] for r in sub) / n, 3),
                "ghost_created": round(sum(r["ghost_created"] for r in sub) / n, 3),
                "ghost_started": round(sum(r["ghost_started"] for r in sub) / n, 3),
                "ghost_completed": round(sum(r["ghost_completed"] for r in sub) / n, 3),
                "pure_bg_ghost_created": round(sum(r["pure_bg_ghost_created"] for r in sub) / n, 3),
                "pure_bg_ghost_started": round(sum(r["pure_bg_ghost_started"] for r in sub) / n, 3),
                "pure_bg_ghost_completed": round(sum(r["pure_bg_ghost_completed"] for r in sub) / n, 3),
                "true_source_loc_exceeded_created": round(sum(r["true_source_loc_exceeded_created"] for r in sub) / n, 3),
                "true_source_loc_exceeded_completed": round(sum(r["true_source_loc_exceeded_completed"] for r in sub) / n, 3),
                "added_path_m": round(sum(r["added_path_m"] for r in sub) / n, 3),
                "realized_misjudgment_risk": round(sum(r["realized_misjudgment_risk"] for r in sub) / n, 3),
                "final_expected_bayes_risk": round(sum(exp_risks) / len(exp_risks), 4) if exp_risks else None,
                "dispatched_sequences": [r["dispatched_order"] for r in sub],
                "mean_planning_time_ms": round(sum(ptimes) / len(ptimes), 4) if ptimes else None,
            }

    summary_path = out_dir / "horizon_dev_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Print compact comparison table for stdout
    for sc in scenarios:
        print(f"=== {sc} ===")
        for m in ["B3", "B4", "SBR_1step_nominal", "SBR_horizon_nominal",
                  "SBR_horizon_mismatch_overconf", "SBR_horizon_mismatch_underconf",
                  "SBR_horizon_mismatch_high_sigma", "SBR_horizon_mismatch_weak_corr"]:
            d = summary[sc][m]
            print(
                f"  {m:32s} | true_rate={d['true_revisit_rate']:.2f} "
                f"ghost(c/s/d)={d['ghost_created']:.1f}/{d['ghost_started']:.1f}/{d['ghost_completed']:.1f} "
                f"bg(c/s/d)={d['pure_bg_ghost_created']:.1f}/{d['pure_bg_ghost_started']:.1f}/{d['pure_bg_ghost_completed']:.1f} "
                f"loc_exc(c/d)={d['true_source_loc_exceeded_created']:.1f}/{d['true_source_loc_exceeded_completed']:.1f} "
                f"add_path={d['added_path_m']:.2f}m risk={d['realized_misjudgment_risk']:.2f} "
                f"expR={d['final_expected_bayes_risk']} seq={d['dispatched_sequences']} ms={d['mean_planning_time_ms']}"
            )


if __name__ == "__main__":
    main()
