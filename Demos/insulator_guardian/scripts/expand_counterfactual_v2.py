"""Freeze all eligible v1-style events before a single development-only expansion."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from scripts import replay_counterfactual as v1

OUTPUT = v1.ARCHIVE.parent / "counterfactual_dev" / "v2"
POLICIES = {"A": ("force_once",), "B": ("nearest_once", "window_once"), "C": ("replan_once",)}
RNG_SEED = 0  # Replay bookkeeping. The frozen controller consumes no random draws.


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def paths_and_inputs():
    dev = v1.ARCHIVE / "development"
    base_path = v1.ARCHIVE / "baseline_protocol.json"
    design_path = dev / "protocol.json"
    base, design = v1.read(base_path), v1.read(design_path)
    v1.validate_seeds(design["development_seeds"], base["evaluation_seeds"],
                      design["reserved_future_confirmation_seeds"])
    protocol = v1.arm_protocol(base, design["arms"]["reference"])
    protocol["protocol_hash"] = v1.sim.digest([design["development_protocol_hash"], "reference",
                                              design["arms"]["reference"]])
    files = [base_path, design_path, Path(__file__), Path(v1.__file__),
             v1.ROOT / "tests/test_replay_counterfactual.py",
             v1.ROOT / "paper/manuscript_cn_v2.md", OUTPUT.parent / "results.csv",
             OUTPUT.parent / "report.md", *(v1.ROOT / name for name in base["source_sha256"])]
    runs = {}
    for scene in design["scenarios"]:
        for seed in design["development_seeds"]:
            folder = dev / "inputs" / scene / str(seed)
            journal_path = dev / "runs" / scene / str(seed) / "reference/B4/events.jsonl.gz"
            public_path, truth_path = folder / "public.json", folder / "truth.json"
            files.extend([public_path, truth_path, journal_path])
            runs[scene, seed] = (public_path, truth_path, journal_path)
    return protocol, runs, {p.resolve().as_posix(): sha(p) for p in files}


def enumerate_run(journal, tolerance):
    """Consider each dispatch under A and B, and each active revisit tick under C."""
    timeouts = {r["task_id"]: r["step"] for r in journal
                if r.get("kind") == "task_timed_out" and r.get("reason") == "task_deadline_elapsed"}
    recent = []
    previous = None
    for row in journal:
        step = row["step"]
        if row["type"] == "revisit_dispatch":
            eligible = [c for c in row["candidates"] if v1.hard_eligible(c)]
            selected = row["selected_candidate_index"]
            if selected is not None:
                yield "A", step, "", "original_dispatched"
            elif not eligible:
                yield "A", step, "", "no_hard_feasible_view"
            elif not all(c["reason"] == "nonpositive_utility" for c in eligible):
                yield "A", step, "", "skip_not_only_nonpositive"
            else:
                target = min(eligible, key=lambda c: (-c["U"], c["outbound_m"], c["track_id"], c["viewpoint_id"]))
                yield "A", step, target["task_id"], ""
            if selected is None:
                yield "B", step, "", "original_did_not_dispatch"
            elif len({c["task_id"] for c in eligible}) < 2:
                yield "B", step, row["candidates"][selected]["task_id"], "fewer_than_two_hard_feasible_tasks"
            else:
                yield "B", step, row["candidates"][selected]["task_id"], ""
        elif row["type"] == "trajectory":
            task = row["task"] or {}
            tid = task.get("task_id")
            if tid != previous:
                recent.clear()
            previous = tid
            recent = (recent + [row["pose"]])[-(v1.STALL_STEPS + 1):]
            if task.get("reason") != "defect_revisit":
                continue
            if tid not in timeouts:
                reason = "not_original_task_deadline_timeout"
            elif step + 1 >= timeouts[tid]:
                reason = "not_before_timeout"
            elif len(recent) < v1.STALL_STEPS + 1:
                reason = "insufficient_motion_history"
            elif not v1.stalled(recent, (task["x"], task["y"]), tolerance):
                reason = "no_eligible_stall"
            else:
                reason = ""
            yield "C", step + 1, tid, reason


def checked_control(protocol, public, archived, events):
    j, states, _, elapsed, rng = v1.replay(protocol, public, events)
    v1.verify_prefix(j, archived)
    for step, state in states.items():
        v1.verify_archived_state(archived, state, step)
    if not rng or set(states) != {e.step for e in events}:
        raise ValueError("control RNG changed or frozen checkpoint missing")
    return states, elapsed


def freeze():
    OUTPUT.mkdir(parents=True, exist_ok=False)
    protocol, runs, hashes = paths_and_inputs()
    rows = []
    controls = []
    for (scene, seed), (public_path, _, journal_path) in runs.items():
        public, archived = v1.read(public_path), v1.journal_read(journal_path)
        items = list(enumerate_run(archived, protocol["mission"]["goal_tolerance_m"]))
        events = [v1.Event(f, step, tid) for f, step, tid, why in items if not why]
        if len(set(events)) != len(events):
            raise ValueError(f"duplicate eligible events in {scene}/{seed}")
        v1_first = list(dict.fromkeys(e.family for e in events))
        first = [next(e for e in events if e.family == family) for family in v1_first]
        if first != v1.eligible_events(archived, protocol["mission"]["goal_tolerance_m"]):
            raise ValueError(f"v1 admission differs in {scene}/{seed}")
        states, elapsed = checked_control(protocol, public, archived, events)
        for family, step, tid, why in items:
            rows.append(dict(scenario=scene, seed=seed, family=family, step=step, original_task=tid,
                             admitted=not why, exclusion=why,
                             allowed_policies="" if why else "|".join(POLICIES[family]),
                             checkpoint_sha256="" if why else v1.sim.digest(states[step]),
                             public_input_hash=archived[0]["public_input_hash"]))
        controls.append(dict(scenario=scene, seed=seed, exact_records=len(archived),
                             checkpoints=len(states), replay_wall_s=elapsed, rng_unchanged=True))
    manifest = OUTPUT / "events.csv"
    v1.csv_table(manifest, rows)
    counts = {family: dict(Counter("admitted" if r["admitted"] else r["exclusion"]
                                  for r in rows if r["family"] == family)) for family in POLICIES}
    write_json(OUTPUT / "freeze.json", {
        "events_sha256": sha(manifest), "scope": "B4 reference arm, archived development seeds only",
        "admission": "All qualifying ticks. Repeated opportunities retained. No sampling. "
                     "A/B opportunity is each archived dispatch decision; C each active revisit trajectory tick.",
        "policies": POLICIES, "counts": counts, "control_checks": controls,
        "rng_seed": RNG_SEED, "rng_fingerprint": v1.rng_fingerprint(),
        "protocol_hash": protocol["protocol_hash"], "mission": protocol["mission"],
        "path_budget": protocol["scheduler"]["utility"]["path_budget"],
        "time_budget": protocol["scheduler"]["utility"]["time_budget"],
        "task_timeout_s": protocol["scheduler"]["target_lifecycle"]["task_timeout_s"],
        "stall_steps": v1.STALL_STEPS, "progress_m": v1.PROGRESS_M, "inputs_and_v1_sha256": hashes,
    })
    print("Frozen before any interventions:", counts, sha(manifest))


def run():
    if (OUTPUT / "execution_started.json").exists() or (OUTPUT / "results.csv").exists():
        raise ValueError("v2 has already started; no second expansion")
    frozen = v1.read(OUTPUT / "freeze.json")
    protocol, runs, hashes = paths_and_inputs()
    manifest = OUTPUT / "events.csv"
    if (sha(manifest) != frozen["events_sha256"] or hashes != frozen["inputs_and_v1_sha256"]
            or v1.rng_fingerprint() != frozen["rng_fingerprint"]):
        raise ValueError("frozen event list, source inputs, or initial random state disagree")
    groups = defaultdict(list)
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r["admitted"] == "True":
                groups[r["scenario"], int(r["seed"])].append(r)
    controls = {}
    for key, (public_path, _, journal_path) in runs.items():
        public, archived = v1.read(public_path), v1.journal_read(journal_path)
        events = [v1.Event(r["family"], int(r["step"]), r["original_task"]) for r in groups[key]]
        states, elapsed = checked_control(protocol, public, archived, events)
        for r, event in zip(groups[key], events):
            if v1.sim.digest(states[event.step]) != r["checkpoint_sha256"]:
                raise ValueError(f"frozen checkpoint differs: {key}/{event}")
        controls[key] = (public, archived, events, states, elapsed)

    write_json(OUTPUT / "execution_started.json", {"events_sha256": sha(manifest),
                                                    "exact_controls": len(controls)})
    output = []
    for (scene, seed), (public, archived, events, states, control_s) in controls.items():
        branches = []
        archived_detections = {r["step"]: r["event"] for r in archived if r["type"] == "detection_event"}
        for r, event in zip(groups[scene, seed], events):
            choices = tuple(r["allowed_policies"].split("|"))
            if choices != POLICIES[event.family]:
                raise ValueError("unexpected policy in frozen list")
            for policy in choices:
                j, new_states, action, elapsed, rng = v1.replay(protocol, public, [event], event, policy)
                v1.verify_prefix(j, archived, event.step)
                if new_states[event.step] != states[event.step] or not rng:
                    raise ValueError(f"branch state or RNG differs: {scene}/{seed}/{event}")
                if any(archived_detections[r["step"]] != r["event"] for r in j
                       if r["type"] == "detection_event" and r["step"] in archived_detections):
                    raise ValueError("fixed detection stream differs")
                candidate_check = "not_applicable_replan"
                if event.family != "C":
                    candidate_check = "unavailable_no_dispatch"
                    if "original_dispatch" in action:
                        original = next(x for x in archived if x["type"] == "revisit_dispatch"
                                        and x["step"] == event.step)
                        if any(original[k] != val for k, val in action["original_dispatch"].items()):
                            raise ValueError("candidate pool or A* costs differ")
                        candidate_check = "exact"
                branches.append((event, policy, j, action, elapsed, candidate_check))

        # Truth is read only after all controller calls for this run have returned.
        truth = v1.read(runs[scene, seed][1])["truth"]
        base = v1.score(archived, truth, protocol)
        for event in events:
            records = [("control", archived, {}, control_s, "exact_control")]
            records.extend((p, j, a, elapsed, check) for e, p, j, a, elapsed, check in branches if e == event)
            for policy, j, action, elapsed, check in records:
                matches, completed, true, ghost_starts, remaining, violations, metrics = v1.score(j, truth, protocol)
                status = action.get("status", "exact_control" if policy == "control" else "no_opportunity")
                unavailable = status not in {"applied", "exact_control"} or violations > 0
                if action.get("route_found") is False:
                    # An attempted legal replan with no path is a measured failure, not a missing result.
                    status = "applied_no_route"
                target = event.task_id
                lost = base[2] - true
                output.append({
                    "scenario": scene, "seed": seed, "family": event.family, "step": event.step,
                    "original_task": target, "policy": policy, "status": status,
                    "unavailable_reason": (status if status not in {"applied", "applied_no_route", "exact_control"}
                                           else ("hard_constraint_violation" if violations else "")),
                    "selected_task": action.get("task_id"), "replan_route_found": action.get("route_found"),
                    "original_task_completed": target in completed,
                    "original_task_recovered": (target in completed and target not in base[1]
                                                if not unavailable else None),
                    "original_task_matches_truth": matches.get(target) is not None,
                    "other_truth_lost": len(lost - {base[0][target]}),
                    "other_truth_lost_ids": "|".join(sorted(lost - {base[0][target]})),
                    "true_completed": len(true), "net_true": len(true) - len(base[2]) if not unavailable else None,
                    "ghost_started": ghost_starts, "delta_ghost_started": ghost_starts - base[3],
                    "ghost_completed": metrics["ghost_completed"],
                    "delta_ghost_completed": metrics["ghost_completed"] - base[6]["ghost_completed"],
                    "pending_at_end": metrics["pending_tasks"], "timeouts": metrics["timeouts"],
                    "remaining_path_m": remaining["path"], "remaining_time_s": remaining["time"],
                    "constraint_violations": violations, "path_m_in_window": metrics["total_path_m"],
                    "sim_elapsed_s": metrics["total_time_s"], "replay_wall_s": elapsed,
                    "candidate_pool_and_astar_check": check,
                    "prefix_and_rng_check": "exact", "checkpoint_sha256": v1.sim.digest(states[event.step]),
                })
    v1.csv_table(OUTPUT / "results.csv", output)
    print(f"{len(controls)} exact controls; {len(output)} event-policy rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "run"))
    random.seed(RNG_SEED)
    np.random.seed(RNG_SEED)
    {"freeze": freeze, "run": run}[parser.parse_args().phase]()
