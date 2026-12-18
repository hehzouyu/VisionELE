from __future__ import annotations

import json

import numpy as np
import pytest

from scripts.smoke_revisit_dispatch import run_case
from src.decision.astar import AStarConfig
from src.decision.map import GridMap
from src.decision.planner import Planner
from src.decision.scheduler import InspectionScheduler, SchedulerConfig
from src.integration.pipeline import Frame, InspectionPipeline, SimRobot
from src.integration.schema import Detection, DetectionEvent
from src.vision.confidence_calibration import METHOD, canonical_hash


def setup(policy="utility", grid=None, **utility):
    grid = grid if grid is not None else GridMap(np.zeros((24, 28), dtype=np.uint8), 0.5)
    planner = Planner(grid, astar_cfg=AStarConfig(connectivity=4), inflate=False)
    config = SchedulerConfig.from_dict({
        "confirmation_mode": "target_lifecycle", "policy": policy, "view_angles": 4,
        "revisit_range": 0.75, "utility": {"max_candidates": 16, **utility},
    })
    scheduler = InspectionScheduler(config, grid)
    scheduler.set_route_estimator(planner.estimate_route_length, planner.dwa_cfg.v_max)
    return grid, scheduler, planner


def observation(x=4.25, y=2.25, conf=0.94):
    return Detection(2, conf, (10, 10, 20, 20), (x, y))


def event(i, *detections):
    return DetectionEvent(f"frame-{i}", i, None, list(detections), i * 0.2)


def confirmed(sched, *detections, first=1):
    created = []
    for i in range(first, first + 3):
        created.extend(sched.submit(event(i, *detections), (2.25, 2.25, 0.0)))
    return created


def chosen_track(sched, task):
    row = sched.lifecycle.tasks[task.task_id]
    return sched.lifecycle.tracks[row["track_id"]]


def test_default_fifo_and_explicit_lifecycle_gate(decision_cfg):
    cfg = SchedulerConfig.from_dict(decision_cfg["scheduler"])
    assert (cfg.policy, cfg.confirmation_mode) == ("fifo", "legacy_k_confirm")
    assert InspectionScheduler(cfg).lifecycle is None
    for policy in ("nearest", "utility"):
        with pytest.raises(ValueError, match="explicit target_lifecycle"):
            InspectionScheduler(SchedulerConfig(policy=policy))


def test_candidates_and_reinspected_tracks_cannot_dispatch_and_replays_do_not_requeue():
    _, sched, _ = setup()
    pose = (2.25, 2.25, 0)
    assert sched.submit(event(1, observation())) == []
    assert sched.next_task(pose) is None
    assert next(iter(sched.lifecycle.tracks.values())).state == "candidate"
    queued, = confirmed(sched, observation(), first=2)
    sched.submit(event(4, observation()))
    assert sched.stats["tasks_created"] == 1
    winner = sched.next_task(pose)
    assert winner.task_id == queued.task_id
    track = chosen_track(sched, winner)
    assert track.state == "confirmed"
    assert not sched.complete(winner)
    sched.start_task(winner)
    assert track.state == "confirmed"
    assert sched.next_task((3.25, 3.25, 0)) == winner
    assert sched.complete(winner) and track.state == "reinspected"
    assert sched.submit(event(5, observation())) == []
    assert sched.next_task(pose) is None


@pytest.mark.parametrize("action", ["cancel", "timeout"])
def test_cancelled_or_timed_out_revisit_does_not_complete(action):
    _, sched, _ = setup()
    confirmed(sched, observation())
    chosen = sched.next_task((2.25, 2.25, 0))
    sched.start_task(chosen)
    if action == "cancel":
        assert sched.cancel_task(chosen)
    else:
        sched.timeout_pending_tasks("smoke_deadline")
    assert chosen_track(sched, chosen).state == "confirmed"
    assert sched.next_task((2.25, 2.25, 0)) is None
    assert not sched.complete(chosen)


@pytest.mark.parametrize("case", ["A", "B", "C"])
def test_three_integrated_synthetic_scenarios(case, tmp_path):
    result = run_case(case, tmp_path)
    assert (tmp_path / f"case_{case}.jsonl").is_file()
    rows = result["decision"]["candidates"]
    assert all(row["collision_status"] == "unavailable" and row["C_collision"] is None for row in rows)
    if case == "A":
        assert any(row["U"] is not None and row["reason"] == "nonpositive_utility" for row in rows)


@pytest.mark.parametrize(("budget", "reason"), [
    ({"path_budget": 0.1}, "path_budget_exceeded"),
    ({"time_budget": 0.1, "observation_duration": 0.2}, "time_budget_exceeded"),
])
def test_each_budget_independently_prevents_dispatch(budget, reason):
    for policy in ("nearest", "utility"):
        _, sched, _ = setup(policy, **budget)
        confirmed(sched, observation())
        assert sched.next_task((2.25, 2.25, 0)) is None
        assert {r["reason"] for r in sched.decision_log[-1]["candidates"]} == {reason}


def test_negative_utility_requires_explicit_override():
    for require_positive in (True, False):
        _, sched, _ = setup(lambda_path=4, lambda_time=0, require_positive=require_positive)
        confirmed(sched, observation())
        winner = sched.next_task((2.25, 2.25, 0))
        assert (winner is None) == require_positive
        assert all(r["U"] < 0 for r in sched.decision_log[-1]["candidates"])


def test_route_length_is_actual_astar_and_does_not_mutate_planner():
    cells = np.zeros((20, 25), dtype=np.uint8)
    cells[:12, 8] = 1
    grid = GridMap(cells, 0.5)
    planner = Planner(grid, astar_cfg=AStarConfig(connectivity=4), inflate=False)
    start, end = (2.25, 2.25), (6.25, 2.25)
    distance = planner.estimate_route_length(start, end)
    assert distance is not None and distance > 8
    assert planner.goal is None and planner.path is None and planner.replans == 0
    assert planner.estimate_route_length(start, (4.25, 2.25)) is None


def test_nearest_and_utility_share_routes_and_recalculate_from_new_start():
    logs = []
    for policy in ("nearest", "utility"):
        grid, sched, planner = setup(policy)
        seen = []

        def measure(a, b):
            seen.append((a, b))
            return planner.estimate_route_length(a, b)

        sched.set_route_estimator(measure, planner.dwa_cfg.v_max)
        sched.add_inspection_point((8.25, 6.25))
        confirmed(sched, observation(), observation(7.25, 4.25))
        sched.next_task((2.25, 2.25, 0))
        first_calls = list(seen)
        first_rows = sched.decision_log[-1]["candidates"]
        seen.clear()
        sched.next_task((3.25, 2.25, 0))
        assert seen[0][0] == (3.25, 2.25) and first_calls[0][0] == (2.25, 2.25)
        logs.append((first_calls, [(r["outbound_m"], r["return_m"], r["baseline_m"]) for r in first_rows]))
        assert sched.map is planner.planning_map is grid
    assert logs[0] == logs[1]


def test_zero_path_weight_removes_its_ranking_effect_and_large_weight_favors_short_detour():
    for weight, expected in ((0, (7.25, 2.25)), (4, (4.25, 2.25))):
        _, sched, _ = setup(lambda_path=weight, lambda_time=0, require_positive=False)
        confirmed(sched, observation(conf=0.61), observation(7.25, 2.25, 0.96))
        chosen = sched.next_task((2.25, 2.25, 0))
        assert chosen_track(sched, chosen).position == expected
        log = sched.decision_log[-1]
        winner = log["candidates"][log["selected_candidate_index"]]
        if weight == 0:
            assert winner["U"] == pytest.approx(winner["benefit_proxy"] * winner["R_risk"])
        else:
            assert winner["additional_path_m"] == min(r["additional_path_m"] for r in log["candidates"])


def test_cumulative_reserved_budget_only_changes_after_dispatch():
    _, sched, _ = setup(path_budget=2.0, lambda_path=0, lambda_time=0)
    confirmed(sched, observation(), observation(6.25, 2.25))
    pose = (2.25, 2.25, 0)
    first = sched.next_task(pose)
    assert first == sched.next_task(pose)
    assert sched.decision_log[-1]["remaining_path_budget_m"] == 2.0
    sched.start_task(first)
    assert sched.complete(first)
    assert sched.next_task(pose) is None
    assert sched.decision_log[-1]["remaining_path_budget_m"] < 2.0


def test_collision_weight_and_missing_calibrator_fail_closed(tmp_path):
    with pytest.raises(ValueError, match="risk is unavailable"):
        setup(lambda_collision=1)
    with pytest.raises(ValueError, match="requires a frozen calibrator"):
        setup(benefit_provider="calibrated_probability")
    p = tmp_path / "split.json"
    p.write_text(json.dumps({"roles": {r: {"status": "data_gap", "images": 0}
                                       for r in ("calibration", "internal_validation", "final_test")}}))
    with pytest.raises(ValueError, match="data_gap"):
        setup(benefit_provider="calibrated_probability", calibrator_path=str(tmp_path / "calibrator.json"),
              calibrator_hash="0" * 64, frozen_split_path=str(p))


def test_wrong_calibrator_hash_rejected_before_using_calibrated_evidence(tmp_path):
    fields = {
        "groups": {}, "images": {}, "grouping_version": "fixture",
        "roles": {r: {"status": "candidate", "images": 1}
                  for r in ("calibration", "internal_validation", "final_test")},
    }
    split = tmp_path / "split.json"
    split.write_text(json.dumps(fields), encoding="utf-8")
    c = tmp_path / "calibrator.json"
    body = {"method": METHOD, "fit": {"status": "ok", "converged": True, "temperature": 2.0},
            "frozen_split_hash": canonical_hash(fields), "grouping_version": "fixture"}
    c.write_text(json.dumps(dict(body, calibrator_hash=canonical_hash(body))), encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        setup(benefit_provider="calibrated_probability", calibrator_path=str(c),
              calibrator_hash="0" * 64, frozen_split_path=str(split))


def test_dispatch_logs_and_order_ignore_truth_metadata():
    def run(inject_truth):
        _, sched, _ = setup()
        for i in range(1, 4):
            raw = event(i, observation(4.25, 2.25), observation(4.25, 5.25)).to_dict()
            if inject_truth:
                raw["true_target_id"] = "ground-truth"
                raw["detections"][0].update(truth_world_xy=[99, 99], is_false_positive=True)
            sched.submit(DetectionEvent.from_dict(raw))
        choice = sched.next_task((2.25, 2.25, 0))
        return choice.to_dict(), sched.decision_log

    assert run(False) == run(False) == run(True)


def test_pipeline_waits_for_configured_dwell_before_actual_reinspection():
    grid, sched, planner = setup(observation_duration=0.4)
    bot = SimRobot(3.5, 2.25)
    pipeline = InspectionPipeline(grid, scheduler=sched, planner=planner, robot=bot, dt=0.2,
                                  detector=lambda frame: [observation()])
    for i in range(1, 4):
        pipeline.process(Frame(frame_id=i, pose=bot.pose, timestamp_s=i * pipeline.dt))
    pipeline.step_index = 3
    first = pipeline.tick()
    assert first.task is not None and first.completed_task is None
    assert chosen_track(sched, first.task).state == "confirmed"
    second = pipeline.tick()
    assert second.completed_task == first.task and chosen_track(sched, first.task).state == "reinspected"
