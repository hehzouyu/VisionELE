"""One intervention per development replay, with the frozen controller as the control."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
import math
from pathlib import Path
import random
import sys
from time import perf_counter
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np

from scripts.audit_stage5_failure import nearest_truth
from scripts.run_paired_dispatch import csv_table, journal_read, read
from scripts.run_stage6_development import arm_protocol, validate_seeds
from src.decision import scheduler as dispatch
from src.integration import paired_dispatch as sim

ARCHIVE = ROOT.parent / "results/stage6_negative_audit"
STALL_STEPS = 8
PROGRESS_M = 0.02


@dataclass(frozen=True)
class Event:
    family: str
    step: int
    task_id: str


def hard_eligible(row):
    return (all(row[key] is not None for key in ("outbound_m", "return_m", "baseline_m"))
            and row["over_path_budget"] is False and row["over_time_budget"] is False)


def stalled(samples, target, tolerance):
    if len(samples) != STALL_STEPS + 1:
        return False
    distances = [math.dist(pose[:2], target) for pose in samples]
    return min(distances) > tolerance and distances[0] - min(distances) < PROGRESS_M


def eligible_events(journal, tolerance):
    """Earliest qualifying event per family and run. No truth or branch outcomes."""
    found = {}
    timeouts = {r["task_id"]: r["step"] for r in journal
                if r.get("kind") == "task_timed_out" and r.get("reason") == "task_deadline_elapsed"}
    recent = []
    previous = None
    for row in journal:
        step = row["step"]
        if row["type"] == "revisit_dispatch":
            eligible = [c for c in row["candidates"] if hard_eligible(c)]
            selected = row["selected_candidate_index"]
            if selected is None and eligible and all(c["reason"] == "nonpositive_utility" for c in eligible):
                target = min(eligible, key=lambda c: (-c["U"], c["outbound_m"], c["track_id"], c["viewpoint_id"]))
                found.setdefault("A", Event("A", step, target["task_id"]))
            if selected is not None and len({c["task_id"] for c in eligible}) >= 2:
                found.setdefault("B", Event("B", step, row["candidates"][selected]["task_id"]))
        elif row["type"] == "trajectory":
            task = row["task"] or {}
            tid = task.get("task_id")
            if tid != previous:
                recent.clear()
            previous = tid
            recent = (recent + [row["pose"]])[-(STALL_STEPS + 1):]
            # Timeout defines the retrospective case set only. The branch rechecks
            # the trigger from its own preceding motion, with no timeout input.
            if tid in timeouts and step + 1 < timeouts[tid] and stalled(recent, (task["x"], task["y"]), tolerance):
                found.setdefault("C", Event("C", step + 1, tid))
    return list(found.values())


def rng_fingerprint():
    engine, vector, cursor, cached, value = np.random.get_state()
    return sim.digest([random.getstate(), engine, vector.tolist(), cursor, cached, value])


def before_tick(pipeline):
    p, s = pipeline.planner, pipeline.scheduler
    life = s.lifecycle
    return {
        "next_step": pipeline.step_index + 1,
        "pose": pipeline.robot.pose,
        "defect_tasks": [t.to_dict() for t in s._defect_tasks],
        "inspection_tasks": [t.to_dict() for t in s._inspection_tasks],
        "task_states": life.tasks,
        "tracks": {k: asdict(v) for k, v in life.tracks.items()},
        "seen_frames": sorted(life._frames),
        "seen_observations": sorted(life._event_ids),
        "life_clock": life.time,
        "reserved": [s._reserved_path, s._reserved_time],
        "route": [p.path, p.path_cells, p.goal.to_dict() if p.goal else None],
        "motion": [p.arrived, p.blocked, p.v_prev, p.w_prev, p.replans, p._steps_since_plan,
                   p._prev_xy, p._stall_steps, p._recovery_steps, p._recovery_anchor],
        "dwell": [pipeline._dwell_task, pipeline._dwell_elapsed],
        "rng": rng_fingerprint(),
    }


def pick(policy, candidates, tasks, now, speed, deadline, mission_time):
    pool = [i for i, row in enumerate(candidates) if hard_eligible(row)]
    if policy == "force_once":
        pool = [i for i in pool if candidates[i]["reason"] == "nonpositive_utility"]
    if policy == "window_once":
        def slack(i):
            row = candidates[i]
            eta = row["outbound_m"] / speed + row["observation_duration_s"] + row["rotation_duration_s"]
            return min(tasks[row["task_id"]]["created_s"] + deadline, mission_time) - now - eta
        pool = [i for i in pool if slack(i) >= 0]

    def key(i):
        row = candidates[i]
        primary = (-row["U"] if policy == "force_once" else
                   (slack(i) if policy == "window_once" else row["outbound_m"]))
        return primary, row["outbound_m"], row["track_id"], row["viewpoint_id"]
    return min(pool, key=key) if pool else None


def replay(protocol, public, events, event=None, policy="control"):
    """Reconstruct the prefix by running the original simulator. Controllers see public inputs only."""
    checks = {e.step for e in events}
    snapshots, action = {}, {}
    original_rank = dispatch.rank_revisits
    rng_start = rng_fingerprint()

    class ObservedPipeline(sim.ExperimentPipeline):
        def tick(self, frame=None):
            step = self.step_index + 1
            if step in checks:
                snapshots[step] = deepcopy_json(before_tick(self))
            if event is None or step != event.step:
                return super().tick(frame)

            if policy == "replan_once":
                previous = self.records[-(STALL_STEPS + 1):]
                goal = self.planner.goal
                if (goal is None or goal.task_id != event.task_id
                        or any(r.task is None or r.task.task_id != event.task_id for r in previous)
                        or not stalled([r.pose for r in previous], goal.xy, self.goal_tolerance)
                        or self.planner.replans >= self.planner.cfg.max_replans):
                    action.update(status="illegal_or_trigger_mismatch")
                else:
                    action.update(status="applied", task_id=goal.task_id,
                                  route_found=self.planner.plan(self.robot.pose) is not None)
                return super().tick(frame)

            def rank_once(**kwargs):
                kwargs["viewpoints"] = list(kwargs["viewpoints"])
                _, log = original_rank(**kwargs)
                if action:
                    raise RuntimeError("more than one dispatch opportunity within branch tick")
                action["original_dispatch"] = deepcopy_json(log)
                idx = pick(policy, log["candidates"], self.scheduler.lifecycle.tasks,
                           kwargs["now"], kwargs["speed"], self.scheduler.lifecycle.cfg.task_timeout_s,
                           protocol["mission"]["max_steps"] * self.dt)
                for row in log["candidates"]:
                    row["selected"] = False
                    if row["reason"] == "best_utility":
                        row["reason"] = "lower_rank"
                log["selected_candidate_index"] = idx
                if idx is None:
                    log["decision"] = "continue_inspection" if kwargs["anchor"] is not None else "wait"
                    action.update(status="no_feasible_window")
                    return None, log
                log["decision"] = "dispatch_revisit"
                row = log["candidates"][idx]
                if not hard_eligible(row):
                    raise RuntimeError("intervention attempted a hard-ineligible viewpoint")
                row.update(selected=True, reason=policy)
                action.update(status="applied", task_id=row["task_id"], viewpoint_id=row["viewpoint_id"])
                return kwargs["viewpoints"][idx], log

            with patch.object(dispatch, "rank_revisits", rank_once):
                return super().tick(frame)

    start = perf_counter()
    with patch.object(sim, "ExperimentPipeline", ObservedPipeline):
        journal, _ = sim.simulate(protocol, public, "B4")
    return (deepcopy_json(journal), snapshots, action, perf_counter() - start,
            rng_fingerprint() == rng_start)


def deepcopy_json(value):
    import json
    return json.loads(json.dumps(value, allow_nan=False))


def verify_prefix(actual, original, before=None):
    def prefix(rows):
        return [r for r in rows if before is None or r["step"] < before]
    a, b = prefix(actual), prefix(original)
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            changed = [k for k in sorted(x.keys() | y.keys()) if x.get(k) != y.get(k)]
            raise ValueError(f"record {i} step {y['step']} {y['type']}: "
                             f"{[(k, y.get(k), x.get(k)) for k in changed[:2]]}")
    if len(a) != len(b):
        raise ValueError(f"journal length {len(a)} != {len(b)}")


def verify_archived_state(journal, state, step):
    """Compare the reconstructable subset directly to archive events."""
    open_tasks = {}
    reserved = [0.0, 0.0]
    pose = journal[0]["initial_pose"]
    for row in journal:
        if row["step"] >= step:
            break
        if row["type"] == "trajectory":
            pose = row["pose"]
        if row["type"] == "target_lifecycle":
            kind = row["kind"]
            if kind in {"task_created", "task_started"}:
                open_tasks[row["task_id"]] = kind.removeprefix("task_")
            elif kind in {"task_completed", "task_cancelled", "task_timed_out"}:
                open_tasks.pop(row["task_id"], None)
        if row["type"] == "revisit_dispatch" and row["selected_candidate_index"] is not None:
            winner = row["candidates"][row["selected_candidate_index"]]
            reserved[0] += winner["additional_path_m"]
            reserved[1] += winner["additional_time_s"]
    live_ids = [t["task_id"] for t in state["defect_tasks"]]
    live_status = {tid: state["task_states"][tid]["state"] for tid in live_ids}
    for field, actual, expected in (("pose", state["pose"], pose),
                                     ("pending task order", live_ids, list(open_tasks)),
                                     ("task status", live_status, open_tasks),
                                     ("budget ledger", state["reserved"], reserved)):
        if actual != expected:
            raise ValueError(f"checkpoint {step} {field}: archive={expected!r}, replay={actual!r}")


def score(journal, truth, protocol):
    """Independent offline matching at creation, with the frozen class and radius rule."""
    radius = protocol["statistics"]["truth_match_radius_m"]
    matched, started, complete = {}, set(), set()
    cfg = journal[0]["scheduler"]["utility"]
    consumed = {"path": 0.0, "time": 0.0}
    violations = 0
    selection = {}
    started_steps = {}
    trajectory = {}
    for row in journal:
        kind = row.get("kind")
        if kind == "task_created":
            matched[row["task_id"]] = nearest_truth(row, truth, radius)[0]
        elif kind == "task_started":
            started.add(row["task_id"])
            started_steps[row["task_id"]] = row["step"]
        elif kind == "task_completed":
            complete.add(row["task_id"])
        if row["type"] == "revisit_dispatch":
            for name, unit in (("path", "m"), ("time", "s")):
                limit = cfg[f"{name}_budget"]
                expected = None if limit is None else max(0.0, limit - consumed[name])
                actual = row[f"remaining_{name}_budget_{unit}"]
                violations += (actual != expected and (actual is None or expected is None
                                                       or abs(actual - expected) > 1e-9))
            idx = row["selected_candidate_index"]
            if idx is not None:
                chosen = row["candidates"][idx]
                tid = chosen["task_id"]
                violations += tid in selection
                selection[tid] = (row["step"], chosen["viewpoint"])
                violations += not hard_eligible(chosen)
                for name, unit in (("path", "m"), ("time", "s")):
                    limit = cfg[f"{name}_budget"]
                    cost = chosen[f"additional_{name}_{unit}"]
                    if limit is not None and consumed[name] + cost > limit + 1e-9:
                        violations += 1
                    consumed[name] += cost
        elif row["type"] == "trajectory":
            trajectory[row["step"]] = row["task"]
    violations += len(started ^ set(selection))
    for tid, (step, viewpoint) in selection.items():
        task = trajectory.get(step)
        violations += (started_steps.get(tid) != step or task is None or task["task_id"] != tid
                       or [task["x"], task["y"]] != viewpoint)
    metrics = sim.metrics_from_journal(protocol, journal, truth)
    true = {matched[t] for t in complete if matched[t] is not None}
    ghost_started = sum(matched[t] is None for t in started)
    if len(true) != metrics["true_first_completions"]:
        raise ValueError("offline identity count disagrees with the frozen metric")
    remaining = {name: None if cfg[f"{name}_budget"] is None else cfg[f"{name}_budget"] - used
                 for name, used in consumed.items()}
    violations += max(0, metrics["total_time_s"] - protocol["mission"]["max_steps"] *
                      protocol["mission"]["dt_s"]) > 1e-9
    violations += metrics["collisions"]
    return matched, complete, true, ghost_started, remaining, violations, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New CSV under results/counterfactual_dev")
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to((ARCHIVE.parent / "counterfactual_dev").resolve()) or output.exists():
        parser.error("output must be a new file under results/counterfactual_dev")
    base = read(ARCHIVE / "baseline_protocol.json")
    dev = ARCHIVE / "development"
    design = read(dev / "protocol.json")
    validate_seeds(design["development_seeds"], base["evaluation_seeds"], design["reserved_future_confirmation_seeds"])
    protocol = arm_protocol(base, design["arms"]["reference"])
    protocol["protocol_hash"] = sim.digest([design["development_protocol_hash"], "reference",
                                           design["arms"]["reference"]])
    cases = []
    counts = defaultdict(int)
    for scene in design["scenarios"]:
        for seed in design["development_seeds"]:
            inp = dev / "inputs" / scene / str(seed)
            public = read(inp / "public.json")
            frozen = journal_read(dev / "runs" / scene / str(seed) / "reference/B4/events.jsonl.gz")
            events = eligible_events(frozen, protocol["mission"]["goal_tolerance_m"])
            j, snapshots, _, seconds, rng = replay(protocol, public, events)
            try:
                verify_prefix(j, frozen)
                for step, state in snapshots.items():
                    verify_archived_state(frozen, state, step)
                if not rng:
                    raise ValueError("global random state changed")
            except ValueError as exc:
                raise SystemExit(f"NO_GO no-intervention replay {scene}/{seed}: {exc}") from exc
            for e in events:
                counts[e.family] += 1
            cases.append((scene, seed, public, inp, frozen, events, snapshots, seconds))
    print(f"Exact controls: {len(cases)}; eligible events: {dict(counts)}")

    rows = []
    for scene, seed, public, inp, frozen, events, snapshots, baseline_s in cases:
        # Only load the evaluator inputs after this run's branch controllers have returned.
        branches = []
        for event in events:
            for policy in {"A": ("force_once",), "B": ("nearest_once", "window_once"),
                           "C": ("replan_once",)}[event.family]:
                j, states, action, seconds, rng = replay(protocol, public, [event], event, policy)
                try:
                    verify_prefix(j, frozen, event.step)
                    if states[event.step] != snapshots[event.step] or not rng:
                        raise ValueError("branch checkpoint or RNG disagrees")
                    if "original_dispatch" in action:
                        expected = next(r for r in frozen if r["type"] == "revisit_dispatch"
                                        and r["step"] == event.step)
                        if any(expected[k] != v for k, v in action["original_dispatch"].items()):
                            raise ValueError("candidate pool or A* costs disagree")
                except (ValueError, KeyError) as exc:
                    raise SystemExit(f"NO_GO branch replay {scene}/{seed}/{event.step}: {exc}") from exc
                branches.append((event, policy, j, action, seconds))
        truth = read(inp / "truth.json")["truth"]
        baseline = score(frozen, truth, protocol)
        for event in events:
            runs = [("control", frozen, {}, baseline_s)] + [(p, j, a, t) for e, p, j, a, t in branches if e == event]
            for policy, j, action, seconds in runs:
                mt, finished, true, ghost_started, remaining, violations, metrics = score(j, truth, protocol)
                target_truth = baseline[0][event.task_id]
                lost = baseline[2] - true
                decision = action.get("status", "exact_control" if policy == "control" else "no_opportunity")
                rows.append({
                    "scenario": scene, "seed": seed, "family": event.family, "step": event.step,
                    "policy": policy, "status": decision, "original_task": event.task_id,
                    "selected_task": action.get("task_id"), "replan_route_found": action.get("route_found"),
                    "original_task_completed": event.task_id in finished,
                    "selected_task_completed": (action["task_id"] in finished if "task_id" in action else None),
                    "other_truth_lost": len(lost - {target_truth}),
                    "other_truth_lost_ids": "|".join(sorted(lost - {target_truth})),
                    "true_completed": len(true), "net_true": len(true) - len(baseline[2]),
                    "ghost_started": ghost_started, "delta_ghost_started": ghost_started - baseline[3],
                    "ghost_completed": metrics["ghost_completed"],
                    "delta_ghost_completed": metrics["ghost_completed"] - baseline[6]["ghost_completed"],
                    "remaining_path_m": remaining["path"], "remaining_time_s": remaining["time"],
                    "constraint_violations": violations, "path_m_in_window": metrics["total_path_m"],
                    "sim_elapsed_s": metrics["total_time_s"], "replay_wall_s": seconds,
                    "checkpoint_sha256": sim.digest(snapshots[event.step]),
                })
    if not rows:
        raise SystemExit("NO_GO no eligible development events")
    output.parent.mkdir(parents=True, exist_ok=True)
    csv_table(output, rows)
    print(f"{len(rows)} rows written to {output}")


if __name__ == "__main__":
    main()
