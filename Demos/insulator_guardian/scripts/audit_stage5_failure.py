"""Read-only, post-hoc attribution for the frozen stage-five event journals."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.integration.paired_dispatch import metrics_from_journal


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows_from(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def write_csv(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted({key for row in rows for key in row}))
        writer.writeheader()
        writer.writerows(rows)


def check_manifest(path, baseline):
    manifest = read(path)
    records = {row["path"]: row for row in manifest["files"]}
    actual = {f.relative_to(baseline).as_posix(): f for f in baseline.rglob("*") if f.is_file()}
    if records.keys() != actual.keys():
        raise ValueError("baseline inventory changed")
    for name, file in actual.items():
        with file.open("rb") as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
        if sha != records[name]["sha256"] or file.stat().st_size != records[name]["bytes"]:
            raise ValueError(f"baseline content changed: {name}")
    return len(records)


def nearest_truth(row, truth, radius):
    matches = sorted((math.dist(row["position"], t["position"]), t["id"])
                     for t in truth if row["class_id"] == t["class_id"])
    if not matches:
        return None, None
    distance, key = matches[0]
    return (key if distance <= radius else None), distance


def pure_origin(sources, truth_ids):
    sources = set(sources)
    if not sources:
        return "unavailable", None
    if len(sources) == 1 and sources <= truth_ids:
        return "single_true_source", next(iter(sources))
    if not sources & truth_ids:
        return "background_only", None
    return "mixed_sources", None


def classify_failure(task, deadline):
    """Attach a terminal explanation without turning a late task into a false detection."""
    if task.get("completed") is not None:
        return "completed"
    if task.get("started") is not None:
        if task.get("arrival") is not None:
            return "arrival_without_finished_dwell"
        if task.get("terminal_reason") == deadline:
            return "started_navigation_at_runtime_cap"
        if task.get("terminal_reason") == "task_deadline_elapsed":
            return "started_navigation_at_task_timeout"
        return "started_navigation_not_completed"
    reasons = task["reasons"]
    if "lower_rank" in reasons:
        return "ranked_behind_other_tasks"
    ordered = (
        ("nonpositive_utility", "nonpositive_utility_skip"),
        ("path_budget_exceeded", "path_budget_rejection"),
        ("time_budget_exceeded", "time_budget_rejection"),
        ("path_and_time_budget_exceeded", "both_budget_rejection"),
        ("unreachable_outbound", "unreachable_viewpoint"),
        ("unreachable_return", "unreachable_viewpoint"),
        ("unreachable_baseline", "unreachable_viewpoint"),
    )
    return next((outcome for key, outcome in ordered if key in reasons), "not_evaluated_before_end")


def reconstruct(journal, public, private, protocol, context):
    truth = private["truth"]
    truth_ids = {t["id"] for t in truth}
    truth_map = {t["id"]: t for t in truth}
    origin_steps = private["observation_provenance"]
    det_by_event = {}
    tasks = {}
    tracks = defaultdict(list)
    confirmed = {}
    state = {}
    dispatch = []
    trajectory = []
    invariants = Counter()
    top_creation = Counter()
    top_completion = Counter()
    last = journal[-1]
    run_cfg = journal[0]["scheduler"]
    life = run_cfg["target_lifecycle"]
    radius = protocol["statistics"]["truth_match_radius_m"]
    for row in journal:
        kind, typ = row.get("kind"), row["type"]
        if typ == "detection_event":
            event = row["event"]
            step = str(event["frame_id"])
            for i, origin in enumerate(origin_steps.get(step, [])):
                det_by_event[f"{event['event_id']}:{i}"] = origin
        elif typ == "trajectory":
            trajectory.append(row)
        elif typ == "revisit_dispatch":
            dispatch.append(row)
        elif typ == "task_created":
            top_creation[row["task"]["task_id"]] += 1
        elif typ == "task_completed":
            top_completion[row["task"].get("task_id")] += 1
        if typ != "target_lifecycle":
            continue
        tid, track = row.get("task_id"), row.get("track_id")
        if kind == "observation":
            tracks[track].append({**row, "origin": det_by_event.get(row["observation_id"])})
        elif kind == "transition":
            if row["new_state"] == "confirmed":
                confirmed[track] = row
                if row["reason"] == "legacy_spatial_confirmation":
                    tracks[track].append({**row, "origin": det_by_event.get(row["observation_id"])})
            if row["new_state"] == "reinspected":
                invariants["reinspected_without_completed"] += state.get(tid) != "completed"
        elif kind == "task_created":
            invariants["duplicate_lifecycle_create"] += tid in tasks
            key, distance = nearest_truth(row, truth, radius)
            sources = Counter(o["origin"] for o in tracks[track] if o["origin"] is not None)
            evidence, origin = pure_origin(sources, truth_ids)
            tasks[tid] = {
                "id": tid, "track": track, "created": row["step"], "position": row["position"],
                "class_id": row["class_id"], "matched": key, "match_distance": distance, "lineage": evidence,
                "origin": origin, "sources": sources, "reasons": Counter(), "started": None, "completed": None,
                "arrival": None, "terminal_reason": None, "selected": None,
            }
            invariants["task_without_confirmation"] += track not in confirmed
            state[tid] = "created"
        elif kind in {"task_started", "task_completed", "task_cancelled", "task_timed_out"}:
            desired = kind.removeprefix("task_")
            if tid not in tasks:
                invariants["transition_without_created"] += 1
                continue
            before = state.get(tid)
            allowed = {"started": ("created",), "completed": ("started",),
                       "cancelled": ("created", "started"), "timed_out": ("created", "started")}
            invariants["illegal_task_transition"] += before not in allowed[desired]
            state[tid] = desired
            if desired in {"started", "completed"}:
                tasks[tid][desired] = row["step"]
            if desired != "started":
                tasks[tid]["terminal_reason"] = row["reason"]
                tasks[tid]["terminal_step"] = row["step"]
    invariants["duplicate_top_level_create"] = sum(max(0, n - 1) for n in top_creation.values())
    invariants["duplicate_top_level_completion"] = sum(n - 1 for task, n in top_completion.items() if task and n > 1)
    invariants["creation_log_disagreement"] = len(set(top_creation) ^ set(tasks))
    invariants["completion_log_disagreement"] = len({t for t in top_completion if t} ^
                                                  {t for t in tasks if tasks[t]["completed"] is not None})
    trajectory_by_step = {r["step"]: r for r in trajectory}
    path_reserved = time_reserved = 0.0
    utility_rows, selected_order = [], []
    for row in dispatch:
        candidates = row["candidates"]
        for c in candidates:
            tasks[c["task_id"]]["reasons"][c["reason"]] += 1
        for metric, amount in (("path", path_reserved), ("time", time_reserved)):
            limit = run_cfg["utility"][f"{metric}_budget"]
            expected = max(0.0, limit - amount) if limit is not None else None
            actual = row[f"remaining_{metric}_budget_{'m' if metric == 'path' else 's'}"]
            invariants["budget_ledger_mismatch"] += (actual != expected and (
                actual is None or expected is None or abs(actual - expected) > 1e-8))
        index = row["selected_candidate_index"]
        winner = candidates[index] if index is not None else None
        if winner:
            tid = winner["task_id"]
            task = tasks[tid]
            live = trajectory_by_step[row["step"]]["task"]
            invariants["selected_execution_mismatch"] += (
                live is None or live["task_id"] != tid or (live["x"], live["y"]) != tuple(winner["viewpoint"])
                or task["started"] != row["step"])
            invariants["duplicate_selection"] += task["selected"] is not None
            task["selected"] = row["step"]
            task["viewpoint"] = winner["viewpoint"]
            path_reserved += winner["additional_path_m"]
            time_reserved += winner["additional_time_s"]
            selected_order.append((task["matched"], tuple(task["position"]), tuple(winner["viewpoint"])))
        if context["method"] == "B4":
            utility_rows.append(utility_row(row, winner, tasks, context, life))
    invariants["started_without_selection"] = sum(
        t["started"] is not None and t["selected"] is None for t in tasks.values())
    inspection_steps = 0
    no_path = 0
    no_path_while_stationary = 0
    stationary_steps = 0
    segment_length = Counter()
    previous = journal[0]["initial_pose"]
    finished_steps = completed_steps(journal)
    for row in trajectory:
        task = row["task"]
        pos = row["pose"]
        dist = math.dist(previous[:2], pos[:2])
        stationary_steps += dist < 1e-8
        segment_length[task["reason"] if task else "idle"] += dist
        previous = pos
        if task and task["reason"] == "inspection":
            inspection_steps += 1
        if task and not row["path"] and row["step"] not in finished_steps:
            no_path += 1
            no_path_while_stationary += dist < 1e-8
        if task and task.get("task_id") is not None:
            tid = task["task_id"]
            if math.dist(pos[:2], (task["x"], task["y"])) <= protocol["mission"]["goal_tolerance_m"]:
                if tasks[tid]["arrival"] is None:
                    tasks[tid]["arrival"] = row["step"]
    for task in tasks.values():
        task["outcome"] = classify_failure(task, "mission_step_limit")
    return (tasks, confirmed, tracks, utility_rows, invariants, {
        "selection_order": selected_order,
        "inspection_points_completed": top_completion[None],
        "inspection_ticks": inspection_steps, "stationary_ticks": stationary_steps,
        "goal_without_path_ticks": no_path, "stationary_goal_without_path_ticks": no_path_while_stationary,
        "executed_path_by_task_type": dict(segment_length),
        "last_pose": trajectory[-1]["pose"], "last_task": trajectory[-1]["task"],
        "stop_reason": last["stop_reason"], "time_s": last["time_s"],
        "path_reserved_m": path_reserved, "time_reserved_s": time_reserved,
    }, dispatch)


def completed_steps(journal):
    return {row["step"] for row in journal if row["type"] == "task_completed"}


def utility_row(row, winner, tasks, context, life):
    rows = row["candidates"]
    feasible = [c for c in rows if c["U"] is not None and not c["over_path_budget"] and not c["over_time_budget"]]

    def key(c):
        return c["track_id"], c["viewpoint_id"]

    variants = {
        "nearest": lambda c: c["outbound_m"],
        "max_benefit": lambda c: -c["benefit_proxy"],
        "min_extra_path": lambda c: c["additional_path_m"],
        "drop_path_cost": lambda c: -(c["U"] + c["lambda_path"] * c["C_path"]),
        "drop_time_cost": lambda c: -(c["U"] + c["lambda_time"] * c["C_time"]),
    }
    out = {**context, "step": row["step"], "total_candidate_views": len(rows),
           "feasible_candidate_views": len(feasible), "feasible_candidate_tasks": len({c["task_id"] for c in feasible}),
           "selected_task": winner["task_id"] if winner else None,
           "selected_view": winner["viewpoint_id"] if winner else None,
           "decision": row["decision"]}
    for label, score in variants.items():
        alt = min(feasible, key=lambda c: (score(c), *key(c)), default=None)
        out[f"{label}_task"] = alt["task_id"] if alt else None
        out[f"{label}_same_view"] = key(winner) == key(alt) if winner and alt else None
        out[f"{label}_same_task"] = winner["task_id"] == alt["task_id"] if winner and alt else None
        out[f"{label}_true_at_original_radius"] = tasks[alt["task_id"]]["matched"] is not None if alt else None
        out[f"{label}_lineage"] = tasks[alt["task_id"]]["lineage"] if alt else None
    for c in rows:
        c["_diagnostic_strength"] = sum(c["class_evidence"].values()) / (
            sum(c["class_evidence"].values()) + life["confirm_evidence"])
        c["_diagnostic_support"] = min(c["unique_frames"] / life["min_unique_frames"], 1)
        c["_diagnostic_freshness"] = 2 ** (-(row["time_s"] - c["last_seen_s"]) / life["evidence_half_life_s"])
    if winner:
        out.update(benefit_proxy=winner["benefit_proxy"], strength=winner["_diagnostic_strength"],
                   support=winner["_diagnostic_support"], freshness=winner["_diagnostic_freshness"],
                   path_penalty=winner["lambda_path"] * winner["C_path"],
                   time_penalty=winner["lambda_time"] * winner["C_time"],
                   selected_true_at_original_radius=tasks[winner["task_id"]]["matched"] is not None,
                   selected_lineage=tasks[winner["task_id"]]["lineage"])
    distinct = {c["task_id"]: c for c in feasible}
    if distinct:
        proxies = [c["benefit_proxy"] for c in distinct.values()]
        out["feasible_proxy_span"] = max(proxies) - min(proxies)
        out["feasible_has_true"] = any(tasks[t]["matched"] is not None for t in distinct)
    return out


def loss_details(public, private, journal, tasks, confirmed, tracks, context, radius, stats):
    truth = private["truth"]
    truth_ids = {row["id"] for row in truth}
    cfg = journal[0]["scheduler"]
    life = cfg["target_lifecycle"]
    thresholds = cfg["defect_confidence"] if cfg["confirmation_mode"] == "legacy_k_confirm" else life["min_observation_confidence"]
    k = cfg["confirm_frames"] if cfg["confirmation_mode"] == "legacy_k_confirm" else life["min_unique_frames"]
    periods = [r["frame_id"] for r in public["frames"]]
    offered, usable = defaultdict(list), defaultdict(list)
    for frame in public["frames"]:
        step = frame["frame_id"]
        for origin, det in zip(private["observation_provenance"][str(step)], frame["detections"]):
            offered[origin].append(step)
            if det["confidence"] >= thresholds:
                usable[origin].append(step)
    details = []
    attestation = defaultdict(list)
    for track, obs in tracks.items():
        for node in obs:
            if node["origin"] is not None:
                attestation[node["origin"]].append((track, node))
    matches = {track: nearest_truth(row, truth, radius)[0] for track, row in confirmed.items()}
    for key in sorted(truth_ids | set(offered)):
        is_true = key in truth_ids
        source_tracks = {track for track, _ in attestation[key]}
        source_tasks = [t for t in tasks.values() if key in t["sources"]]
        matched = [t for t in tasks.values() if t["matched"] == key]
        linked = matched if is_true and matched else source_tasks
        completed = [t for t in matched if t["completed"] is not None]
        longest, running = 0, 0
        for step in periods:
            running = 0 if step in offered[key] else running + 1
            longest = max(longest, running)
        flags = []
        if periods[0] not in offered[key] and is_true:
            flags.append("initial_miss")
        if longest >= max(2, k) and is_true:
            flags.append("consecutive_miss")
        if len(source_tracks) > 1:
            flags.append("multiple_tracks_per_origin")
        if any(len({x["origin"] for x in tracks[t] if x["origin"] is not None}) > 1 for t in source_tracks):
            flags.append("multiple_origins_in_track")
        decays = [r["reason"] for r in journal if r["type"] == "target_lifecycle"
                  and r.get("track_id") in source_tracks and r.get("new_state") == "decayed"]
        if "observation_window_elapsed" in decays:
            flags.append("time_window_evidence")
        if "evidence_decayed" in decays:
            flags.append("evidence_decay")
        source_obs = sorted(attestation[key], key=lambda z: (z[1]["step"], z[0]))
        for (prev_track, prev), (track, obs) in zip(source_obs, source_obs[1:]):
            if prev_track == track or cfg["confirmation_mode"] == "legacy_k_confirm":
                continue
            if prev["class_id"] != obs["class_id"]:
                flags.append("class_association_candidate")
            if math.dist(prev["position"], obs["position"]) > life["association_radius_m"]:
                flags.append("spatial_association_candidate")
            if life.get("association_mode") == "fixed_cells":
                scale = life["association_radius_m"]
                if tuple(math.floor(x / scale) for x in prev["position"]) != tuple(math.floor(x / scale) for x in obs["position"]):
                    flags.append("spatial_cell_boundary")
            if life.get("temporal_decay", True) and obs["time_s"] - prev["time_s"] > life["association_gap_s"]:
                flags.append("time_gap_association_candidate")
        matched_confirmation = any(truth_key == key for truth_key in matches.values())
        source_confirmation = bool(source_tracks.intersection(confirmed))
        if context["method"] == "B0":
            primary = "fixed_patrol_no_reinspection"
        elif is_true and completed:
            primary = "completed_and_matched"
        elif is_true and any(t["completed"] is not None and t["matched"] != key and t["origin"] == key for t in source_tasks):
            primary = "truth_localization_match_failed"
        elif linked:
            ranked = sorted(linked, key=lambda t: (-(t["completed"] is not None), -(t["arrival"] is not None),
                                                    -(t["started"] is not None), -(t["selected"] is not None),
                                                    t["created"], t["id"]))
            primary = ranked[0]["outcome"]
        elif not offered[key]:
            primary = "no_initial_observation"
        elif len(usable[key]) < k:
            primary = "insufficient_eligible_observations"
        elif matched_confirmation or source_confirmation:
            primary = "confirmed_without_task"
        elif "class_association_candidate" in flags:
            primary = "class_association_candidate"
        elif "spatial_association_candidate" in flags or "spatial_cell_boundary" in flags:
            primary = "spatial_association_candidate"
        elif "time_window_evidence" in flags or "time_gap_association_candidate" in flags:
            primary = "temporal_association_candidate"
        elif "evidence_decay" in flags:
            primary = "decayed_before_confirmation"
        else:
            primary = "confirmation_threshold_not_met_or_unresolved"
        details.append({
            **context, "origin": key, "origin_kind": "true" if is_true else "background",
            "observed_frames": len(offered[key]), "eligible_observations": len(usable[key]),
            "initial_miss": "initial_miss" in flags, "longest_miss_frames": longest if is_true else None,
            "associated_tracks": len(source_tracks), "associated_observations": len(attestation[key]),
            "source_confirmed": source_confirmation, "matched_confirmation": matched_confirmation,
            "task_ids": ";".join(t["id"] for t in linked), "created": len(linked),
            "selected": sum(t["selected"] is not None for t in linked),
            "started": sum(t["started"] is not None for t in linked),
            "arrived": sum(t["arrival"] is not None for t in linked),
            "completed_origin_tasks": sum(t["completed"] is not None for t in source_tasks),
            "completed_matched_true": len(completed) if is_true else None,
            "primary_outcome": primary, "additional_evidence": ";".join(sorted(set(flags))),
        })
    summary = {**context, **{f"frozen_{k}": v for k, v in stats.items() if isinstance(v, (int, float))}}
    for row in details:
        key = f"{row['origin_kind']}_{row['primary_outcome']}"
        summary[key] = summary.get(key, 0) + 1
        for flag in filter(None, row["additional_evidence"].split(";")):
            key = f"{row['origin_kind']}_flag_{flag}"
            summary[key] = summary.get(key, 0) + 1
    for task in tasks.values():
        if task["matched"] is None:
            key = f'ghost_task_{task["outcome"]}'
            summary[key] = summary.get(key, 0) + 1
    return details, summary


def compare_methods(members, audit):
    """Pair by identical scene/seed; compare exact creation and execution separately."""
    main = {"low_error", "medium_synthetic_error", "high_error"}
    for (scenario, seed), runs in members.items():
        for a, b in (("B4", "B3"), ("B4", "B2"), ("A1", "B4"), ("A2", "B4"), ("A3", "B4")):
            left, right = runs[a], runs[b]
            out = audit.setdefault(f"{scenario}:{a}-{b}", Counter())
            out["pairs"] += 1
            for key in ("created_signatures", "created_ghost_count", "completed_target_ids", "selection_order",
                        "completed_target_count", "confirmation_signatures"):
                out[f"identical_{key}"] += left[key] == right[key]
            if (scenario in main or scenario == "correlated_fp") and (a, b) == ("B4", "B3"):
                l, r = left["dispatches"], right["dispatches"]
                for key in l.keys() & r.keys():
                    out["same_dispatch_contexts"] += 1
                    out["common_geometry_and_route_checks"] += l[key] == r[key]


def dispatch_signature(dispatch):
    result = {}
    for row in dispatch:
        candidates = row["candidates"]
        identity = tuple((c["task_id"], c["viewpoint_id"], tuple(c["viewpoint"])) for c in candidates)
        key = (row["step"], tuple(row["robot_xy"]), tuple(row["next_inspection_xy"] or ()),
               row["remaining_path_budget_m"], row["remaining_time_budget_s"], identity)
        result[key] = [(c["outbound_m"], c["return_m"], c["baseline_m"], c["over_path_budget"],
                        c["over_time_budget"]) for c in candidates]
    return result


def write_track_scores(baseline, output):
    records = []
    for directory in sorted((baseline / "runs").glob("*/*/B4")):
        result = read(directory / "result.json")
        if result["status"] != "ok":
            continue
        context = {k: result[k] for k in ("scenario", "seed", "method")}
        journal = rows_from(directory / "events.jsonl.gz")
        life = journal[0]["scheduler"]["target_lifecycle"]
        for row in journal:
            if row["type"] == "target_lifecycle" and row.get("kind") == "transition" and row["new_state"] == "confirmed":
                evidence = sum(row["evidence"].values())
                strength = evidence / (evidence + life["confirm_evidence"])
                support = min(row["window_frame_count"] / life["min_unique_frames"], 1)
                records.append({
                    **context, "kind": "at_confirmation", "step": row["step"], "track_id": row["track_id"],
                    "strength": strength, "support": support, "freshness": 1.0,
                    "class_evidence_sum": evidence, "benefit_proxy": strength * support, "observed_window_frames": row["window_frame_count"],
                })
            elif row["type"] == "revisit_dispatch":
                by_track = {c["track_id"]: c for c in row["candidates"]}
                for track, c in by_track.items():
                    evidence = sum(c["class_evidence"].values())
                    records.append({
                        **context, "kind": "dispatch_snapshot", "step": row["step"], "track_id": track,
                        "strength": evidence / (evidence + life["confirm_evidence"]),
                        "support": min(c["unique_frames"] / life["min_unique_frames"], 1),
                        "freshness": 2 ** (-(row["time_s"] - c["last_seen_s"]) / life["evidence_half_life_s"]),
                        "class_evidence_sum": evidence, "benefit_proxy": c["benefit_proxy"],
                        "observed_total_frames": c["unique_frames"],
                    })
    write_csv(output / "utility_track_scores.csv", records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--track-scores-only", action="store_true")
    args = parser.parse_args()
    baseline, out = args.baseline.resolve(), args.output.resolve()
    if out == baseline or out.is_relative_to(baseline):
        raise ValueError("audit output must be outside the read-only baseline")
    count = check_manifest(out / "baseline_manifest.json", baseline)
    if args.track_scores_only:
        write_track_scores(baseline, out)
        assert check_manifest(out / "baseline_manifest.json", baseline) == count
        return
    protocol = read(baseline / "protocol.json")
    summary, details, utility, localization, task_rows = [], [], [], [], []
    all_invariants = Counter()
    paired, by_method = defaultdict(dict), defaultdict(Counter)
    failures = []
    for directory in sorted((baseline / "runs").glob("*/*/*")):
        result = read(directory / "result.json")
        context = {k: result[k] for k in ("scenario", "seed", "method")}
        if result["status"] != "ok":
            failures.append(context)
            continue
        path = baseline / "inputs" / result["scenario"] / str(result["seed"])
        public, private = read(path / "public.json"), read(path / "truth.json")
        journal = rows_from(directory / "events.jsonl.gz")
        computed = metrics_from_journal(protocol, journal, private["truth"])
        all_invariants["stored_metric_disagreement"] += any(v != result[k] for k, v in computed.items())
        tasks, confirmed, tracks, mechanism, check, travel, dispatch = reconstruct(journal, public, private, protocol, context)
        all_invariants.update(check)
        radius = protocol["statistics"]["truth_match_radius_m"]
        details_run, summary_run = loss_details(public, private, journal, tasks, confirmed, tracks, context, radius, computed)
        details.extend(details_run)
        summary.append({**summary_run, **{k: v for k, v in travel.items() if k not in {
            "selection_order", "last_pose", "last_task", "executed_path_by_task_type"
        }}, **{f"executed_{k}_m": v for k, v in travel["executed_path_by_task_type"].items()}})
        utility.extend(mechanism)
        for task in tasks.values():
            row = {**context, **task, "sources": json.dumps(task["sources"], sort_keys=True),
                   "reasons": json.dumps(task["reasons"], sort_keys=True)}
            task_rows.append(row)
            if result["scenario"] == "calibration_large" and task["matched"] is None:
                same_class = sorted((math.dist(task["position"], t["position"]), t["id"])
                                    for t in private["truth"] if t["class_id"] == task["class_id"])
                origin = next((t for t in private["truth"] if t["id"] == task["origin"]), None)
                actual = next((r for r in journal if r.get("kind") == "task_completed"
                               and r.get("task_id") == task["id"]), None)
                obs = tracks[task["track"]]
                association = [math.dist(a["position"], b["position"]) for a, b in zip(obs, obs[1:])
                               if b["step"] <= task["created"]]
                localization.append({
                    **row, "same_class_truth_candidates": json.dumps(same_class),
                    "origin_localization_error_m": math.dist(task["position"], origin["position"]) if origin else None,
                    "max_adjacent_link_observation_distance_m": max(association, default=None),
                    "association_gate_m": journal[0]["scheduler"]["target_lifecycle"]["association_radius_m"],
                    "association_distance_note": "adjacent-observation proxy; original assignment edge cost not logged",
                    "truth_match_radius_m": radius,
                    "completion_event": json.dumps(actual, ensure_ascii=False) if actual else None,
                })
        stats = by_method[(result["scenario"], result["method"])]
        stats.update({"runs": 1, "inspection_points_completed": travel["inspection_points_completed"],
                      "stationary_ticks": travel["stationary_ticks"], "goal_without_path_ticks": travel["goal_without_path_ticks"],
                      "stationary_goal_without_path_ticks": travel["stationary_goal_without_path_ticks"]})
        paired[(result["scenario"], result["seed"])][result["method"]] = {
            "created_signatures": sorted((tuple(t["position"]), t["class_id"], t["created"]) for t in tasks.values()),
            "confirmation_signatures": sorted((tuple(r["position"]), r["class_id"], r["step"]) for r in confirmed.values()),
            "created_ghost_count": computed["ghost_created"],
            "selection_order": travel["selection_order"],
            "completed_target_ids": sorted({t["matched"] for t in tasks.values()
                                            if t["matched"] is not None and t["completed"] is not None}),
            "completed_target_count": computed["true_first_completions"],
            "dispatches": dispatch_signature(dispatch),
        }
    comparisons = {}
    if not failures:
        compare_methods(paired, comparisons)
    count_after = check_manifest(out / "baseline_manifest.json", baseline)
    write_csv(out / "loss_breakdown.csv", summary)
    write_csv(out / "target_loss_details.csv", details)
    write_csv(out / "task_lifecycle_attribution.csv", task_rows)
    write_csv(out / "utility_mechanism_analysis.csv", utility)
    write_track_scores(baseline, out)
    write_csv(out / "localization_truth_coupling.csv", localization)
    write_json(out / "implementation_audit.json", {
        "protocol_hash": protocol["protocol_hash"], "baseline_files_verified_before": count,
        "baseline_files_verified_after": count_after, "runs_audited": len(summary), "failed_sources": failures,
        "invariant_violations": all_invariants, "pair_comparisons": comparisons,
        "navigation_by_scenario_method": {f"{s}:{m}": value for (s, m), value in by_method.items()},
        "paired_controller_note": "compare only logged identical robot position, anchor, budget and viewpoint sets",
        "limitations": ["legacy counters log confirmations, not rejected association edges",
                        "trajectory records do not store inside-tick planner failure flags",
                        "association failure labels from legacy logs are diagnostic evidence, not causal counterfactuals",
                        "truth lineage is an offline diagnostic; frozen score still uses class and geometry"],
    })
    print(f"audited {len(summary)} runs and {count_after} unchanged source files")


if __name__ == "__main__":
    main()
