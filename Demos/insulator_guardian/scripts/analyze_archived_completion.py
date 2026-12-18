"""Read-only secondary analysis of the Stage 5 B3/B4 journals."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
import csv
import gzip
import hashlib
import itertools
import json
import math
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.integration.paired_dispatch import digest, grid_for

RESULTS = ROOT.parent / "results"
ARCHIVE = RESULTS / "paired_dispatch/stage5_v1-b3d0d6d5f81d"
AUDIT = RESULTS / "stage6_negative_audit"
OUTPUT = RESULTS / "archived_completion_bounds_v1"
SCHEDULER_BLOB = "a05c76879986c45a0dd2ec9a620ab048a629cb71"
MAX_TARGETS = 8
MAX_VIEWS = 1200
EPS = 1e-8


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def code_and_manifest():
    manifest = read_json(AUDIT / "baseline_manifest.json")
    code = manifest["frozen_code_sha256"]
    for name in ("src/integration/paired_dispatch.py", "src/integration/pipeline.py",
                 "src/integration/schema.py", "src/decision/map.py", "src/decision/planner.py",
                 "src/decision/dwa.py", "src/decision/target_lifecycle.py"):
        require(sha((ROOT / name).read_bytes()) == code[name], f"source_hash:{name}")
    source = subprocess.check_output(["git", "cat-file", "blob", SCHEDULER_BLOB], cwd=ROOT)
    require(sha(source.replace(b"\n", b"\r\n")) == code["src/decision/scheduler.py"],
            "frozen_scheduler_hash")
    frozen = ModuleType("src.decision._archived_scheduler")
    sys.modules[frozen.__name__] = frozen
    exec(compile(source, "<verified Stage 5 scheduler>", "exec"), frozen.__dict__)
    files = {r["path"]: r for r in manifest["files"]}
    return frozen, files, manifest["protocol_hash"]


def checked_file(path, files):
    data = path.read_bytes()
    reference = files[path.relative_to(ARCHIVE).as_posix()]
    require(len(data) == reference["bytes"] and sha(data) == reference["sha256"],
            f"archive_hash:{path.name}")
    return data


def unique_by(rows, key):
    index = {row[key]: row for row in rows}
    require(len(index) == len(rows), f"duplicate:{key}")
    return index


@dataclass(frozen=True)
class Task:
    key: str
    target: str
    release: int
    deadline: int
    views: tuple
    earliest: tuple = ()


def at_tick(seconds, dt):
    tick = round(seconds / dt)
    require(abs(tick * dt - seconds) <= EPS, "clock_not_tick_aligned")
    return tick


class ArchiveArm:
    def __init__(self, directory, context, frozen, files, expected_policy):
        p, public, private, grid, protocol_hash = context
        m = p["mission"]
        self.dt = m["dt_s"]
        self.end = m["max_steps"]
        self.initial = tuple(p["map"]["initial_pose"][:2])
        self.radius = m["goal_tolerance_m"]
        self.speed = m["v_max_mps"]
        self.period = m["dispatch_period_steps"]
        lines = gzip.decompress(checked_file(directory / "events.jsonl.gz", files)).splitlines()
        events = [json.loads(line) for line in lines]
        result = json.loads(checked_file(directory / "result.json", files))
        start, end = events[0], events[-1]
        self.protocol = start["protocol_hash"]
        self.input_hash = start["public_input_hash"]
        self.config = start["scheduler"]
        require(start["type"] == "run_start" and start["step"] == 0
                and result["status"] == "ok" and result["journal_hash"] == digest(events)
                and start["method"] == directory.name == result["method"]
                and start["initial_pose"] == p["map"]["initial_pose"]
                and result["config_hash"] == digest(self.config)
                and self.protocol == result["protocol_hash"] == protocol_hash
                and self.input_hash == result["public_input_hash"] == digest(public)
                and self.config["policy"] == expected_policy
                and self.config["confirmation_mode"] == "target_lifecycle", "run_identity_or_inputs")
        require(end["type"] == "run_end" and end["step"] == self.end
                and end["time_s"] == self.end * self.dt
                and end["stop_reason"] == "mission_step_limit", "global_deadline")
        self.horizon = at_tick(self.config["target_lifecycle"]["task_timeout_s"], self.dt)
        duration = self.config["utility"]["observation_duration"]
        self.dwell = max(1, math.ceil((duration - 1e-9) / self.dt))
        require(self.horizon > 0 and duration > 0 and self.dwell > 0, "deadline_or_dwell_semantics")
        geometry_config = dict(self.config, utility=dict(self.config["utility"]))
        geometry_config["utility"]["risk_by_class"] = {
            int(key): value for key, value in self.config["utility"]["risk_by_class"].items()
        }
        scheduler = frozen.InspectionScheduler(frozen.SchedulerConfig.from_dict(geometry_config), grid)
        scheduler.set_map(grid.inflate(m["robot_radius_m"] + m["safety_margin_m"]))
        self.geometry = scheduler._revisit_viewpoints
        trajectory = unique_by([e for e in events if e["type"] == "trajectory"], "step")
        require(set(trajectory) == set(range(1, self.end + 1))
                and all(e["time_s"] == tick * self.dt for tick, e in trajectory.items()),
                "trajectory_coverage")
        self.poses = {tick: tuple(e["pose"][:2]) for tick, e in trajectory.items()}
        self.poses[0] = self.initial
        require(all(math.dist(self.poses[t - 1], self.poses[t]) <= self.speed * self.dt + EPS
                    for t in range(1, self.end + 1)), "archived_speed_exceeds_model")

        raw = {row["event"]["frame_id"]: row for row in events if row["type"] == "detection_event"}
        expected = {row["frame_id"]: row["detections"] for row in public["frames"] if row["detections"]}
        require(set(raw) == set(expected) and all(
            raw[tick]["pose"] is None and raw[tick]["step"] == tick
            and raw[tick]["event"]["detections"] == detections
            for tick, detections in expected.items()), "detection_stream")
        origins = {}
        for tick, row in raw.items():
            labels = private["observation_provenance"][str(tick)]
            require(len(labels) == len(expected[tick]), "provenance_coverage")
            origins.update({f"{row['event']['event_id']}:{i}": label for i, label in enumerate(labels)})

        self.truth = unique_by(private["truth"], "id")
        life = [e for e in events if e["type"] == "target_lifecycle"]
        self.created = unique_by([x for x in life if x["kind"] == "task_created"], "task_id")
        self.starts = unique_by([x for x in life if x["kind"] == "task_started"], "task_id")
        self.completed = unique_by([x for x in life if x["kind"] == "task_completed"], "task_id")
        terminals = unique_by([x for x in life if x["kind"] in
                               {"task_completed", "task_cancelled", "task_timed_out"}], "task_id")
        require(self.created.keys() == terminals.keys() and self.completed.keys() <= self.starts.keys(),
                "task_terminal_chain")
        self.history = defaultdict(list)
        for row in life:
            if row["kind"] != "observation":
                continue
            series = self.history[row["track_id"]]
            obs = tuple(row["position"])
            prev = series[-1][1] if series else obs
            mean = tuple(a + (b - a) / (len(series) + 1) for a, b in zip(prev, obs))
            require(row["time_base"] == "stream_seconds"
                    and row["step"] == at_tick(row["time_s"], self.dt)
                    and row["observation_id"] in origins, "track_history_clock_or_source")
            series.append((row["step"], mean, origins[row["observation_id"]]))

        for event in self.created.values():
            tick = event["step"]
            require(event["time_base"] == "stream_seconds" and tick == at_tick(event["time_s"], self.dt)
                    and self.track_at(event["track_id"], tick) == tuple(event["position"]),
                    "creation_clock_or_position")
            terminal = terminals[event["task_id"]]
            if terminal["reason"] == "task_deadline_elapsed":
                require(terminal["step"] == tick + self.horizon, "expiry_tick")

        self.selected = {}
        for row in events:
            if row["type"] != "revisit_dispatch":
                continue
            tick = row["step"]
            displayed = defaultdict(list)
            for candidate in row["candidates"]:
                displayed[candidate["task_id"]].append(candidate)
            for candidates in displayed.values():
                center = self.track_at(candidates[0]["track_id"], tick - 1)
                options = sorted(self.geometry(center),
                                 key=lambda item: (math.dist(self.poses[tick - 1], item[1][:2]), item[0]))
                limit = self.config["utility"]["max_candidates"]
                found = [(c["viewpoint_id"], tuple(c["viewpoint"])) for c in candidates]
                require(found == [(key, pose[:2]) for key, pose in options[:limit]], "candidate_geometry")
            selected = row["selected_candidate_index"]
            if selected is not None:
                candidate = row["candidates"][selected]
                key = candidate["task_id"]
                require(key not in self.selected and tick % self.period == 0
                        and candidate["selected"] and candidate["outbound_m"] is not None
                        and candidate["over_path_budget"] is False
                        and candidate["over_time_budget"] is False
                        and candidate["reason"] == {"nearest": "nearest_astar",
                                                   "utility": "best_utility"}[expected_policy],
                        "archive_dispatch_legality")
                self.selected[key] = (tick, tuple(candidate["viewpoint"]))

        require(self.selected.keys() == self.starts.keys(), "dispatch_start_link")
        for key, started in self.starts.items():
            begin, service_xy = self.selected[key]
            release = self.created[key]["step"]
            require(begin == started["step"] and release < begin < release + self.horizon, "start_window")
            if key in self.completed:
                done = self.completed[key]["step"]
                first_dwell = done - self.dwell + 1
                require(begin <= first_dwell <= done < release + self.horizon and done <= self.end,
                        "completed_outside_window")
                require(all(trajectory[t]["task"]["task_id"] == key
                            and tuple(trajectory[t]["task"][axis] for axis in ("x", "y")) == service_xy
                            and math.dist(self.poses[t-1], self.poses[t]) <= EPS
                            and math.dist(self.poses[t], service_xy) <= self.radius + EPS
                            for t in range(first_dwell, done + 1)), "archived_arrival_and_dwell")
        self.result = result

    def track_at(self, key, tick):
        return next(center for step, center, _ in reversed(self.history[key]) if step <= tick)

    def identity(self, task, match_radius):
        evidence = {origin for step, _, origin in self.history[task["track_id"]] if step <= task["step"]}
        distances = sorted((math.dist(task["position"], t["position"]), t["id"])
                           for t in self.truth.values() if t["class_id"] == task["class_id"])
        matched = distances[0][1] if distances and distances[0][0] <= match_radius else None
        if len(distances) > 1 and distances[1][0] - distances[0][0] <= EPS and matched:
            return matched, "ambiguous_geometric_identity"
        if len(evidence) != 1:
            return matched, "ambiguous_source_identity"
        origin = next(iter(evidence))
        if origin not in self.truth:
            return matched, "background_task"
        if matched is None:
            reason = ("localization_over_tolerance" if self.truth[origin]["class_id"] == task["class_id"]
                      else "source_class_mismatch")
            return matched, reason
        return matched, "aligned" if matched == origin else "geometric_source_disagreement"

    def task_views(self, task):
        release = task["step"]
        last = min(self.end, release + self.horizon - 1)
        first = {}
        for tick in range(release + 1, last + 1):
            if tick % self.period == 0:
                center = self.track_at(task["track_id"], tick - 1)
                for _, pose in self.geometry(center):
                    first.setdefault(pose[:2], tick - 1)
        return tuple(sorted(first.items()))


def encode(values):
    return json.dumps(values, ensure_ascii=False, separators=(",", ":"))


def align_pair(protocol, scene, seed, frozen, files, protocol_hash, grid):
    label = {"scenario": scene, "seed": seed}
    directory = ARCHIVE / "inputs" / scene / str(seed)
    public, private = [json.loads(checked_file(directory / name, files))
                       for name in ("public.json", "truth.json")]
    require(public["scenario"] == scene and public["seed"] == seed
            and public["map_hash"] == digest(grid.grid.tolist()), "map_or_input_key")
    ctx = protocol, public, private, grid, protocol_hash
    root = ARCHIVE / "runs" / scene / str(seed)
    a = ArchiveArm(root / "B3", ctx, frozen, files, "nearest")
    b = ArchiveArm(root / "B4", ctx, frozen, files, "utility")
    require({k: v for k, v in a.config.items() if k != "policy"}
            == {k: v for k, v in b.config.items() if k != "policy"}, "different_scheduler_inputs")
    radius = protocol["statistics"]["truth_match_radius_m"]
    ma = {key: a.identity(event, radius) for key, event in a.created.items()}
    mb = {key: b.identity(event, radius) for key, event in b.created.items()}
    for arm, matches in ((a, ma), (b, mb)):
        count = len({matches[key][0] for key in arm.completed if matches[key][0] is not None})
        require(count == arm.result["true_first_completions"], "frozen_completion_count_disagreement")

    tasks, records = [], []
    for key in sorted(a.created.keys() | b.created.keys()):
        left, right = a.created.get(key), b.created.get(key)
        target = None
        views = ()
        deadline = None
        if left is None or right is None:
            reason = "not_created_in_B3" if left is None else "not_created_in_B4"
        elif any(left[k] != right[k] for k in
                 ("track_id", "step", "time_s", "class_id", "position", "event_id")):
            reason = "creation_conditions_differ"
        elif ma[key] != mb[key]:
            reason = "identity_disagreement"
        else:
            target, reason = ma[key]
            deadline = min(a.end, left["step"] + a.horizon - 1)
            if reason == "aligned":
                track = left["track_id"]
                h3 = [item for item in a.history[track] if item[0] < deadline]
                h4 = [item for item in b.history[track] if item[0] < deadline]
                if h3 != h4:
                    reason = "viewpoint_history_differs"
                else:
                    timed_views = a.task_views(left)
                    views = tuple(x[0] for x in timed_views)
                    require(all(arm.selected[key][1] in views
                                          for arm in (a, b) if key in arm.selected),
                            "aligned_service_geometry_incomplete")
                    tasks.append(Task(key, target, left["step"], deadline, views,
                                      tuple(x[1] for x in timed_views)))
        def arm_field(row, field):
            return row[field] if row else None
        records.append(dict(label, record_type="task", task_id=key, reason=reason,
                            B3_truth=ma.get(key, (None,))[0], B4_truth=mb.get(key, (None,))[0],
                            B3_identity=ma.get(key, (None, None))[1],
                            B4_identity=mb.get(key, (None, None))[1],
                            B3_created=arm_field(left, "step"), B4_created=arm_field(right, "step"),
                            B3_class=arm_field(left, "class_id"), B4_class=arm_field(right, "class_id"),
                            B3_position=encode(arm_field(left, "position")),
                            B4_position=encode(arm_field(right, "position")),
                            deadline_tick=deadline, candidate_count=len(views),
                            candidate_hash=digest(timed_views) if views else ""))
    for target in sorted(a.truth):
        if not any(match == target for match, _ in itertools.chain(ma.values(), mb.values())):
            lineage_reasons = {r["reason"] for r in records if r["record_type"] == "task"
                               if any(target == origin for arm in (a, b)
                                      if (created := arm.created.get(r["task_id"]))
                                      for tick, _, origin in arm.history[created["track_id"]]
                                      if tick <= created["step"])}
            records.append(dict(label, record_type="truth_opportunity", truth_id=target,
                                reason=("not_matched_at_creation:" + "|".join(sorted(lineage_reasons))
                                        if lineage_reasons else "no_task_created_for_target")))
    target_set = {job.target for job in tasks}
    c3 = {job.target for job in tasks if job.key in a.completed}
    c4 = {job.target for job in tasks if job.key in b.completed}
    witnesses = dict(label, status="aligned" if tasks else "empty_common_set",
                     C3=encode(sorted(c3)), C4=encode(sorted(c4)),
                     B3_only=encode(sorted(c3 - c4)), B4_only=encode(sorted(c4 - c3)),
                     both=encode(sorted(c3 & c4)), neither=encode(sorted(target_set - c3 - c4)),
                     B3_only_count=len(c3 - c4), B4_only_count=len(c4 - c3),
                     both_count=len(c3 & c4), neither_count=len(target_set - c3 - c4),
                     net_B4_minus_B3=len(c4) - len(c3), L=max(len(c3), len(c4)),
                     B3_witness_events=encode([(t.key, a.completed[t.key]["step"]) for t in tasks
                                               if t.key in a.completed]),
                     B4_witness_events=encode([(t.key, b.completed[t.key]["step"]) for t in tasks
                                               if t.key in b.completed]))
    reasons = Counter(row["reason"] for row in records if row["record_type"] == "task")
    summary = dict(label, record_type="pair", reason=witnesses["status"], input_hash=a.input_hash,
                   map_hash=public["map_hash"], initial_pose=encode(protocol["map"]["initial_pose"]),
                   included_tasks=len(tasks), excluded_tasks=sum(reasons.values()) - len(tasks),
                   common_truths=len(target_set), full_truth_count=len(a.truth),
                   deadline_ticks=a.horizon, global_deadline_tick=a.end, dwell_ticks=a.dwell,
                   exclusion_counts=encode(dict(sorted((k, v) for k, v in reasons.items() if k != "aligned"))))
    parameters = a.initial, a.speed * a.dt, a.radius, a.dwell
    return [summary, *records], witnesses, tasks, parameters


def travel_ticks(left, right, movement, margin):
    distances = np.linalg.norm(np.asarray(left)[:, None, :] - np.asarray(right)[None, :, :], axis=2)
    return np.maximum(0, np.ceil((distances - margin - EPS) / movement - EPS)).astype(int)


def earliest(task):
    return np.maximum(task.release, task.earliest if task.earliest else task.release)


def optimize(tasks, initial, movement, radius, dwell):
    """Exact DP within the relaxation. One label per (truth subset, task, viewpoint)."""
    inf = 10**6
    bits = {target: 1 << i for i, target in enumerate(sorted({task.target for task in tasks}))}
    tasks = [task for task in tasks if task.views]
    if not tasks:
        return 0, 0, [], 0
    first = [np.maximum(earliest(job), travel_ticks([initial], job.views, movement, radius)[0]) + dwell
             for job in tasks]
    independent = len({job.target for job, times in zip(tasks, first) if times.min() <= job.deadline})
    if len(bits) > MAX_TARGETS or sum(len(t.views) for t in tasks) > MAX_VIEWS:
        return independent, None, [], 0
    labels, parents, distances = {}, {}, {}
    best = (0, -1, -1)
    for i, (job, times) in enumerate(zip(tasks, first)):
        labels[bits[job.target], i] = np.where(times <= job.deadline, times, inf)
    for mask in range(1, 1 << len(bits)):
        for i, job in enumerate(tasks):
            times = labels.get((mask, i))
            if times is None or times.min() == inf:
                continue
            if mask.bit_count() > best[0].bit_count():
                best = mask, i, int(times.argmin())
            for j, after in enumerate(tasks):
                bit = bits[after.target]
                if mask & bit:
                    continue
                if (i, j) not in distances:
                    distances[i, j] = travel_ticks(job.views, after.views, movement, 2 * radius)
                incoming = times[:, None] + distances[i, j]
                previous = np.argmin(incoming, axis=0)
                end = np.maximum(earliest(after), incoming.min(axis=0)) + dwell
                end[end > after.deadline] = inf
                dest = mask | bit, j
                old = labels.setdefault(dest, np.full(len(after.views), inf))
                for v in np.flatnonzero(end < old):
                    parents[dest[0], dest[1], int(v)] = mask, i, int(previous[v])
                    old[v] = end[v]
    order = []
    cursor = best
    while cursor[0]:
        mask, i, v = cursor
        order.append(dict(task=tasks[i].key, target=tasks[i].target, viewpoint=tasks[i].views[v],
                          complete_tick=int(labels[mask, i][v])))
        cursor = parents.get(cursor, (0, -1, -1))
    return independent, best[0].bit_count(), list(reversed(order)), len(labels)


def exhaustive(tasks, initial, movement, radius, dwell):
    """Literal orders and viewpoint choices for small fixtures."""
    def ticks(distance, margin):
        return max(0, math.ceil((distance - margin - EPS) / movement - EPS))
    best = 0
    for size in range(1, len(tasks) + 1):
        for plan in itertools.permutations(tasks, size):
            if len({t.target for t in plan}) != size:
                continue
            for viewpoints in itertools.product(*(t.views for t in plan)):
                last, now, margin = initial, 0, radius
                for t, pose in zip(plan, viewpoints):
                    ready = (t.earliest[t.views.index(pose)] if t.earliest else t.release)
                    now = max(t.release, ready, now + ticks(math.dist(last, pose), margin)) + dwell
                    if now > t.deadline:
                        break
                    last, margin = pose, 2 * radius
                else:
                    best = size
    return best


def check_plan(tasks, order, initial, movement, radius, dwell):
    jobs = {t.key: t for t in tasks}
    previous, clock, margin, seen = initial, 0, radius, set()
    for row in order:
        task = jobs[row["task"]]
        view = row["viewpoint"]
        dticks = int(travel_ticks([previous], [view], movement, margin)[0, 0])
        ready = task.earliest[task.views.index(view)] if task.earliest else task.release
        end = max(task.release, ready, clock + dticks) + dwell
        require(view in task.views and row["target"] == task.target and task.target not in seen
                and end == row["complete_tick"] <= task.deadline, "joint_sequence_invalid")
        seen.add(task.target)
        previous, clock, margin = view, end, 2 * radius


def validate():
    t = Task
    fixtures = [
        ("shared_deadline", [t("a", "a", 0, 2, ((1, 0),)),
                             t("b", "b", 0, 2, ((-1, 0),))], (2, 1)),
        ("release_and_stationary_tick", [t("a", "a", 2, 2, ((0, 0),))], (0, 0)),
        ("release_allows_preposition", [t("a", "a", 3, 4, ((3, 0),))], (1, 1)),
        ("multiple_views_and_duplicate_truth", [t("a", "x", 0, 2, ((1, 0), (0, 0))),
                                                t("b", "x", 0, 1, ((0, 0),)),
                                                t("c", "y", 0, 3, ((1, 0),))], (2, 2)),
        ("tolerance_boundary", [t("a", "a", 0, 1, ((0.2, 0),))], (1, 1)),
        ("dwell_requires_separate_tick", [t("a", "a", 0, 1, ((1.21, 0),))], (0, 0)),
        ("candidate_first_legal_dispatch", [t("a", "a", 0, 3, ((0, 0),), (3,))], (0, 0)),
    ]
    params = (0, 0), 1, 0.2, 1
    for name, tasks, expected in fixtures:
        independent, joint, order, _ = optimize(tasks, *params)
        require((independent, joint) == expected and joint == exhaustive(tasks, *params), name)
        check_plan(tasks, order, *params)
    return [name for name, _, _ in fixtures]


def alignment():
    frozen, files, protocol_hash = code_and_manifest()
    protocol = json.loads(checked_file(ARCHIVE / "protocol.json", files))
    grid = grid_for(protocol["map"])
    require(protocol["protocol_hash"] == protocol_hash
            and len(protocol["scenarios"]) == 14
            and len(protocol["evaluation_seeds"]) == 24, "frozen_protocol_inventory")
    records, instances = [], []
    for scene in sorted(protocol["scenarios"]):
        for seed in protocol["evaluation_seeds"]:
            try:
                rows, witness, tasks, params = align_pair(protocol, scene, seed, frozen, files,
                                                         protocol_hash, grid)
            except (ValueError, KeyError, TypeError, StopIteration) as exc:
                records.append(dict(scenario=scene, seed=seed, record_type="pair",
                                    reason="unverifiable:" + str(exc)))
                instances.append(dict(scenario=scene, seed=seed, status="unverifiable", reason=str(exc)))
            else:
                records.extend(rows)
                instances.append(dict(scenario=scene, seed=seed, status=witness["status"],
                                      witness=witness, jobs=tasks, params=params))
    return records, instances


def solve(instances):
    bounds, exact_small, errors = [], 0, []
    for case in instances:
        label = {k: case[k] for k in ("scenario", "seed")}
        if case["status"] == "unverifiable":
            bounds.append(dict(label, status="alignment_unverifiable", reason=case["reason"]))
            continue
        jobs, params = case["jobs"], case["params"]
        witness = case["witness"]
        independent, joint, order, labels = optimize(jobs, *params)
        if joint is not None:
            check_plan(jobs, order, *params)
            max_product = math.prod(max(1, len(job.views)) for job in jobs)
            if len(jobs) <= 4 and max_product <= 5000:
                require(joint == exhaustive(jobs, *params), "archived_small_exhaustive_disagreement")
                exact_small += 1
        upper = independent if joint is None else joint
        if not witness["L"] <= upper <= independent <= len({job.target for job in jobs}):
            errors.append(dict(label, B3=witness["C3"], B4=witness["C4"], L=witness["L"], U=upper))
        bounds.append(dict(label, status=("model_error" if errors and
                                          all(errors[-1][k] == label[k] for k in label)
                                          else "joint_exact" if joint is not None else "enumeration_limit"),
                           independent=independent, U=upper, joint_U=joint, L=witness["L"],
                           unidentified=upper - witness["L"],
                           competition_gap=(independent - joint if joint is not None else None),
                           common_truths=len({job.target for job in jobs}), dp_labels=labels,
                           order=encode(order), all_witnesses_covered=witness["L"] <= upper))
    return bounds, exact_small, errors


def aggregate(records, instances, bounds):
    scenarios = sorted({row["scenario"] for row in bounds})
    data = []
    for scene in scenarios:
        rows = [r for r in records if r["scenario"] == scene]
        pairs = [r for r in rows if r["record_type"] == "pair"]
        tasks = [r for r in rows if r["record_type"] == "task"]
        solved = [r for r in bounds if r["scenario"] == scene and r["status"] == "joint_exact"]
        witnesses = [x["witness"] for x in instances if x["scenario"] == scene and x.get("witness")]
        exclusion = Counter(row["reason"] for row in tasks if row["reason"] != "aligned")
        missing = Counter(row["reason"] for row in rows if row["record_type"] == "truth_opportunity")
        n_common = sum(r["reason"] == "aligned" for r in pairs)
        data.append(dict(
            scenario=scene, total_pairs=len(pairs), comparable_pairs=n_common,
            comparable_pair_fraction=n_common / len(pairs),
            empty_common_pairs=sum(r["reason"] == "empty_common_set" for r in pairs),
            unverifiable_pairs=sum(r["reason"].startswith("unverifiable:") for r in pairs),
            included_tasks=sum(r["reason"] == "aligned" for r in tasks),
            excluded_tasks=sum(exclusion.values()), exclusion_counts=encode(dict(exclusion)),
            truth_opportunity_exclusions=encode(dict(missing)),
            full_truth_opportunities=sum(r.get("full_truth_count", 0) for r in pairs),
            common_truth_opportunities=sum(r["common_truths"] for r in solved),
            solved_pairs=len(solved),
            solved_nonempty_pairs=sum(r["common_truths"] > 0 for r in solved),
            competition_pairs=sum(r["competition_gap"] > 0 for r in solved),
            exact_at_L_pairs=sum(r["unidentified"] == 0 and r["common_truths"] > 0 for r in solved),
            no_tightening_pairs=sum(r["U"] == r["common_truths"] and r["common_truths"] > 0 for r in solved),
            independent=sum(r["independent"] for r in solved), U=sum(r["U"] for r in solved),
            L=sum(r["L"] for r in solved), unidentified=sum(r["unidentified"] for r in solved),
            B3_only=sum(r["B3_only_count"] for r in witnesses),
            B4_only=sum(r["B4_only_count"] for r in witnesses), both=sum(r["both_count"] for r in witnesses),
            neither=sum(r["neither_count"] for r in witnesses),
            net_B4_minus_B3=sum(r["net_B4_minus_B3"] for r in witnesses),
            both_directions_same_pair_zero_net=sum(r["B3_only_count"] > 0 and r["B4_only_count"] > 0
                                                   and r["net_B4_minus_B3"] == 0 for r in witnesses)))
    return data


def plots(data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [r["scenario"] for r in data]
    y = np.arange(len(names))
    for name, series, xlabel in (
        ("fig_completion_bounds", (("independent", "Single-target ceiling"),
                                   ("U", "Joint upper bound"), ("L", "Archived lower bound")),
         "Unique completions across nonempty, exactly solved pairs"),
        ("fig_witness_exchange", (("B3_only", "B3 only"), ("B4_only", "B4 only"),
                                  ("net_B4_minus_B3", "Net B4 minus B3")),
         "Target counts by pair; positive net favors B4"),
    ):
        fig, ax = plt.subplots(figsize=(10.2, 7.1))
        for i, (key, legend) in enumerate(series):
            ax.barh(y + (i - 1) * 0.24, [r[key] for r in data], height=0.23, label=legend)
        numerator = "solved_nonempty_pairs" if name == "fig_completion_bounds" else "comparable_pairs"
        ax.set_yticks(y, [f"{n}  ({r[numerator]}/{r['total_pairs']})"
                          for n, r in zip(names, data)])
        ax.invert_yaxis()
        ax.axvline(0, color="#333333", linewidth=0.8)
        ax.set_xlabel(xlabel)
        ax.legend(loc="best")
        ax.grid(axis="x", alpha=.25)
        fig.tight_layout()
        fig.savefig(OUTPUT / f"{name}.png", dpi=180)
        plt.close(fig)
        keys = ["scenario", numerator, "total_pairs"] + [key for key, _ in series]
        with (OUTPUT / f"{name}_data.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=keys)
            writer.writeheader()
            writer.writerows({key: row[key] for key in keys} for row in data)


def main():
    require(not OUTPUT.exists(), "analysis output exists; refusing to overwrite")
    records, instances = alignment()
    OUTPUT.mkdir()
    write_csv(OUTPUT / "task_alignment.csv", records)
    alignment_hash = sha((OUTPUT / "task_alignment.csv").read_bytes())
    print("Alignment frozen:", alignment_hash, flush=True)
    witnesses = [x.get("witness", {k: v for k, v in x.items() if k != "jobs"}) for x in instances]
    write_csv(OUTPUT / "archived_witnesses.csv", witnesses)
    fixtures = validate()
    bounds, exact_small, errors = solve(instances)
    write_csv(OUTPUT / "completion_bounds.csv", bounds)
    data = aggregate(records, instances, bounds)
    write_csv(OUTPUT / "scenario_counts.csv", data)
    plots(data)
    checks = dict(alignment_sha256=alignment_hash, code_sha256=sha(Path(__file__).read_bytes()),
                  verified_archive_file_count=1 + 336 * 6,
                  scheduler_blob=SCHEDULER_BLOB, fixtures=fixtures,
                  archived_exhaustive=exact_small, anomalies=errors,
                  statuses=dict(Counter(row["status"] for row in bounds)))
    (OUTPUT / "validation_counts.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
    print(checks)


if __name__ == "__main__":
    main()
