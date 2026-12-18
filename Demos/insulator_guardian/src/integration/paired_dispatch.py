"""Frozen-input dispatch experiments and evaluator-only reconstruction."""
from __future__ import annotations

import hashlib
import json
import math
from copy import deepcopy

import numpy as np

from ..decision.astar import AStarConfig
from ..decision.dwa import DWAConfig
from ..decision.map import FREE, OCCUPIED, GridMap
from ..decision.planner import Planner, PlannerConfig
from ..decision.scheduler import InspectionScheduler, SchedulerConfig
from .detection_cache import CachedFrame, DetectionCache, CacheReplay, observation_id
from .pipeline import InspectionPipeline, SimRobot
from .schema import Detection, DetectionEvent


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode("utf-8")).hexdigest()


def grid_for(spec: dict) -> GridMap:
    cells = np.full(tuple(spec["shape"]), FREE, dtype=np.uint8)
    cells[[0, -1], :] = OCCUPIED
    cells[:, [0, -1]] = OCCUPIED
    for r0, r1, c0, c1 in spec["interior_obstacles"]:
        cells[r0:r1, c0:c1] = OCCUPIED
    return GridMap(cells, spec["resolution_m"])


def draw(scene, seed, frame, item, channel):
    """Open interval uniform draw addressed independently of control and task count."""
    key = digest([scene, seed, frame, item, channel])
    return (int(key[:13], 16) + 0.5) / (2 ** 52)


def scene_inputs(config: dict, scene: str, seed: int) -> tuple[dict, dict]:
    noise = dict(config["scenarios"]["medium_synthetic_error"], **config["scenarios"][scene])
    model, spec, mission = config["noise_model"], config["map"], config["mission"]
    grid = grid_for(spec)
    media = f"{scene}-{seed}"
    truths = []
    for i, (x, y) in enumerate(spec["defect_centers"]):
        shift = spec["object_xy_jitter_m"]
        truth_xy = [x + shift * (2 * draw(scene, seed, -1, i, "origin_x") - 1),
                    y + shift * (2 * draw(scene, seed, -1, i, "origin_y") - 1)]
        truths.append({"id": f"object-{i}", "position": truth_xy, "class_id": 2 if i != 1 else 1,
                       "first_opportunity_s": mission["first_frame"] * mission["dt_s"]})
    background = spec["background_centers"]
    start, burst_xy, burst_class, observed = None, None, None, []
    nframes = mission["observation_frames"]
    for k in range(nframes):
        detections, origin = [], []
        for i, item in enumerate(truths):
            miss = draw(scene, seed, k, i, "miss") < noise["p_miss"]
            force = (noise.get("consecutive_miss", False) and i == 0
                     and model["continuous_miss_first_frame"] <= k <
                     model["continuous_miss_first_frame"] + model["continuous_miss_frames"])
            if miss or force:
                continue
            obs_xy = [
                x + noise["jitter_m"] * (2 * draw(scene, seed, k, i, f"xy_{d}") - 1)
                + noise.get("calibration_bias_m", 0) * model["calibration_bias_direction"][d]
                for d, x in enumerate(item["position"])
            ]
            score = model["true_confidence_mean"] + model["true_confidence_half_range"] * (
                2 * draw(scene, seed, k, i, "score") - 1)
            detections.append((item["class_id"], score, obs_xy))
            origin.append(item["id"])
        trigger = draw(scene, seed, k, "fp", "trigger")
        if noise["fp_mode"] == "burst":
            duration = model["burst_length_frames"]
            if start is not None and k - start >= duration:
                start = None
            if start is None and trigger < noise["p_fp"] / duration:
                start = k
                burst_xy = background[int(draw(scene, seed, k, "fp", "background") * len(background))]
                burst_class = 1 + int(draw(scene, seed, k, "fp", "class") * 2)
            if start is not None:
                fp_xy = [
                    x + (k - start) * model["burst_drift_m_per_frame"] * (1 if d == 0 else -1)
                    + model["burst_walk_half_range_m"] * (2 * draw(scene, seed, k, "fp", f"walk_{d}") - 1)
                    for d, x in enumerate(burst_xy)
                ]
                score = model["false_confidence_mean"] + model["false_confidence_half_range"] * (
                    2 * draw(scene, seed, k, "fp", "score") - 1)
                detections.append((burst_class, score, fp_xy))
                origin.append(f"burst-{start}")
        elif trigger < noise["p_fp"]:
            spot = background[int(draw(scene, seed, k, "fp", "background") * len(background))]
            xy = [x + model["fp_position_half_range_m"] * (2 * draw(scene, seed, k, "fp", f"xy_{d}") - 1)
                  for d, x in enumerate(spot)]
            score = model["false_confidence_mean"] + model["false_confidence_half_range"] * (
                2 * draw(scene, seed, k, "fp", "score") - 1)
            detections.append((1 + int(draw(scene, seed, k, "fp", "class") * 2), score, xy))
            origin.append(f"iid-{k}")
        step = mission["first_frame"] + k * mission["observation_period_steps"]
        public = [Detection(cls, min(.995, max(.01, score + noise.get("confidence_shift", 0))),
                            (300, 220, 340, 260), world_xy=tuple(pos)).to_dict()
                  for cls, score, pos in detections]
        observed.append((step, public, origin))
    rows = [{"frame_id": step, "detections": detections} for step, detections, _ in observed]
    public = {"id": media, "map_hash": digest(grid.grid.tolist()), "scenario": scene,
              "seed": seed, "noise": noise, "frames": rows}
    private = {"truth": truths, "observation_provenance": {str(step): origin for step, _, origin in observed},
               "rng": "SHA256-52 key scenario/seed/frame/item/channel, without shared mutable state"}
    return public, private


def method_config(protocol, noise, method):
    cfg = deepcopy(protocol["scheduler"])
    cfg["utility"]["risk_by_class"] = {int(k): value for k, value in cfg["utility"]["risk_by_class"].items()}
    cfg.update(policy="fifo" if method == "B0" else ("nearest" if method in {"B1", "B2", "B3"} else "utility"))
    cfg["confirmation_mode"] = "legacy_k_confirm" if method in {"B0", "B1", "B2"} else "target_lifecycle"
    cfg["routed_legacy_confirmation"] = method in {"B1", "B2"}
    if method == "B1":
        cfg["confirm_frames"] = 1
    if "path_budget" in noise:
        cfg["utility"]["path_budget"] = noise["path_budget"]
    if "window_s" in noise:
        cfg["target_lifecycle"]["evidence_window_s"] = noise["window_s"]
    if method == "A1":
        cfg["target_lifecycle"]["temporal_decay"] = False
    elif method == "A2":
        cfg["target_lifecycle"]["association_mode"] = "fixed_cells"
    elif method == "A3":
        cfg["utility"]["lambda_path"] = 0.0
    return cfg


class ExperimentScheduler(InspectionScheduler):
    def __init__(self, config, grid, stream, period, enabled):
        super().__init__(config, grid, stream)
        self.period = period
        self.step = 0
        self.enabled = enabled

    def submit(self, event, *args, **kwargs):
        return super().submit(event, *args, **kwargs) if self.enabled else []

    def next_task(self, current_pose=None):
        if self.step % self.period:
            return super().next_task()
        return super().next_task(current_pose)


class ExperimentPipeline(InspectionPipeline):
    def __init__(self, *args, **kwargs):
        self.journal = []
        super().__init__(*args, **kwargs)

    def _ledger(self, record):
        self.journal.append({"step": self.step_index, **record})


def simulate(protocol, public, method):
    """Controller entry receives the public input only. Truth is kept outside this call."""
    mission, spec = protocol["mission"], protocol["map"]
    grid = grid_for(spec)
    if public["map_hash"] != digest(grid.grid.tolist()):
        raise ValueError("input map differs from frozen map")
    dt = mission["dt_s"]
    raw_by_step = {row["frame_id"]: row["detections"] for row in public["frames"]}
    media = public["id"]
    frames = []
    for step in range(1, mission["max_steps"] + 1):
        event = DetectionEvent(
            observation_id("simulation", "paired_dispatch", media, step), step, None,
            [Detection.from_dict(d) for d in raw_by_step.get(step, [])], step * dt,
        )
        frames.append(CachedFrame(media, event, observation_station="simulated_fixed_network"))
    cache = DetectionCache("simulation", "paired_dispatch", protocol["commit"], {"model": public["noise"]}, frames)
    replay = CacheReplay(cache, media)
    cfg = method_config(protocol, public["noise"], method)
    planner = Planner(
        grid, astar_cfg=AStarConfig(connectivity=mission["astar_connectivity"]),
        dwa_cfg=DWAConfig(dt=dt, robot_radius=mission["robot_radius_m"], v_max=mission["v_max_mps"],
                          w_max=mission["w_max_radps"], w_min=-mission["w_max_radps"]),
        planner_cfg=PlannerConfig(goal_tolerance=mission["goal_tolerance_m"],
                                  safety_margin=mission["safety_margin_m"]),
    )
    scheduler = ExperimentScheduler(SchedulerConfig.from_dict(cfg), grid, replay.stream_id,
                                    mission["dispatch_period_steps"], enabled=method != "B0")
    pipeline = ExperimentPipeline(
        grid, planner=planner, scheduler=scheduler, robot=SimRobot(*spec["initial_pose"]),
        inspect_points=spec["inspection_points"], dt=dt, goal_tolerance=mission["goal_tolerance_m"], replay=replay,
    )
    pipeline.journal.append({"type": "run_start", "step": 0, "method": method,
                             "protocol_hash": protocol["protocol_hash"], "public_input_hash": digest(public),
                             "initial_pose": spec["initial_pose"], "scheduler": cfg})
    grace = 0
    last_observation = public["frames"][-1]["frame_id"]
    stop = "mission_step_limit"
    for step in range(1, mission["max_steps"] + 1):
        scheduler.step = step
        record = pipeline.tick()
        clearance = float(grid.nearest_obstacle_distance(*record.pose[:2]))
        pipeline.journal.append({
            "type": "trajectory", "step": step, "time_s": step * dt, "pose": record.pose,
            "clearance_m": clearance if math.isfinite(clearance) else None,
            "contact": clearance < mission["robot_radius_m"],
            "task": record.task.to_dict() if record.task else None, "path": record.path,
        })
        idle = record.task is None and not record.created_tasks and step >= last_observation
        grace = grace + 1 if idle else 0
        if grace >= mission["idle_grace_steps"]:
            stop = "idle_after_observation_horizon"
            break
    if stop == "mission_step_limit":
        scheduler.timeout_pending_tasks(stop)
        pipeline._flush_lifecycle_log()
    pipeline.journal.append({"type": "run_end", "step": step, "stop_reason": stop,
                             "time_s": step * dt, "pending_tasks": scheduler.queue_size})
    return pipeline.journal, cfg


def metrics_from_journal(protocol, journal, truth):
    """Apply fixed class/position association only after control has finished."""
    by_id = {row["id"]: row for row in truth}
    confirmed, seen, complete = {}, {}, {}
    previous, previous_contact, path, collisions, clearance = None, False, 0.0, 0, []
    ghost_created = ghost_completed = repeated = timeout = unreachable = budget = nonpositive = 0

    def match(row):
        center, cls = row["position"], row["class_id"]
        hits = [(math.dist(center, t["position"]), t["id"]) for t in truth if cls == t["class_id"]]
        d, key = min(hits, default=(math.inf, None))
        return key if d <= protocol["statistics"]["truth_match_radius_m"] else None

    for row in journal:
        kind = row.get("kind")
        if row["type"] == "run_start":
            previous = row["initial_pose"][:2]
        if row["type"] == "trajectory":
            path += math.dist(previous, row["pose"][:2])
            previous = row["pose"][:2]
            if row["clearance_m"] is not None:
                clearance.append(row["clearance_m"])
            collisions += bool(row["contact"]) and not previous_contact
            previous_contact = bool(row["contact"])
        if row["type"] == "revisit_dispatch":
            for c in row["candidates"]:
                unreachable += c["reason"].startswith("unreachable")
                budget += bool(c["over_time_budget"] or c["over_path_budget"])
                nonpositive += c["reason"] == "nonpositive_utility"
        if row["type"] != "target_lifecycle":
            continue
        if kind == "transition" and row["new_state"] == "confirmed" and row["old_state"] != "confirmed":
            key = match(row)
            if key is not None:
                confirmed.setdefault(key, row["time_s"])
        if kind == "task_created":
            key = match(row)
            seen[row["task_id"]] = key
            ghost_created += key is None
        elif kind == "task_completed":
            key = seen[row["task_id"]]
            if key is None:
                ghost_completed += 1
            elif key in complete:
                repeated += 1
            else:
                complete[key] = row["time_s"]
        elif kind == "task_timed_out":
            timeout += 1
    delays = [t - by_id[k]["first_opportunity_s"] for k, t in confirmed.items()]
    return {
        "truth_count": len(truth), "true_first_completions": len(complete), "true_repeat_completions": repeated,
        "true_revisit_rate": len(complete) / len(truth), "true_missed_confirmation_rate": 1 - len(confirmed) / len(truth),
        "ghost_created": ghost_created, "ghost_completed": ghost_completed,
        "confirmation_delay_s": math.fsum(delays) / len(delays) if delays else None,
        "total_path_m": path, "total_time_s": journal[-1]["time_s"],
        "path_per_true_revisit_m": path / len(complete) if complete else None,
        "timeouts": timeout, "collisions": collisions, "min_clearance_m": min(clearance) if clearance else None,
        "unreachable_viewpoints": unreachable, "budget_rejections": budget, "nonpositive_skips": nonpositive,
        "tasks_created": len(seen), "pending_tasks": journal[-1]["pending_tasks"],
        "stop_reason": journal[-1]["stop_reason"],
    }
