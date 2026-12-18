from __future__ import annotations

from dataclasses import replace

import pytest

from src.decision.scheduler import InspectionScheduler, SchedulerConfig
from src.decision.target_lifecycle import LifecycleConfig, TargetLifecycle
from src.integration.detection_cache import CacheReplay, CachedFrame, DetectionCache, observation_id
from src.integration.pipeline import Frame, InspectionPipeline, SimRobot
from src.integration.schema import Detection, DetectionEvent, TaskPoint


def detection(x=6.0, y=6.0, cls=2, confidence=0.9):
    return Detection(cls, confidence, (10, 12, 28, 35), (x, y))


def frame(index, *detections, time=None, event_id=None):
    return DetectionEvent(event_id or f"frame-{index}", index, None, list(detections),
                          index * 0.5 if time is None else time)


def scheduler(open_map, **options):
    return InspectionScheduler(SchedulerConfig(
        confirmation_mode="target_lifecycle", target_lifecycle=LifecycleConfig(**options),
    ), open_map)


def observe_three(sched, first=0, x=6, cls=2):
    tasks = []
    for index in range(first, first + 3):
        tasks.extend(sched.submit(frame(index, detection(x=x, cls=cls)), (3.0, 6.0, 0.0)))
    return tasks


def test_consecutive_frames_update_single_target_and_viewpoints():
    manager = TargetLifecycle(LifecycleConfig())
    for index, x in enumerate((6.0, 6.1, 5.9)):
        manager.update(frame(index, detection(x=x)), viewpoint=f"station-{index // 2}")
    track, = manager.tracks.values()
    assert track.position == pytest.approx((6, 6))
    assert track.position_uncertainty == "unknown"
    assert track.observation_count == track.unique_frame_count == 3
    assert track.observation_viewpoints == ["station-0", "station-1"]
    assert track.state == "confirmed"
    assert track.evidence_source == "raw_confidence"
    transition = track.evidence_timeline[-1]
    assert (transition["old_state"], transition["new_state"]) == ("candidate", "confirmed")
    assert transition["observation_id"] == "frame-2:0"
    assert transition["evidence"][2] >= transition["thresholds"]["confirm_evidence"]


def test_duplicate_event_or_frame_does_not_add_evidence():
    manager = TargetLifecycle(LifecycleConfig())
    event = frame(0, detection())
    manager.update(event)
    manager.update(event)
    manager.update(frame(0, detection(x=6.1), event_id="different-packet"))
    track, = manager.tracks.values()
    assert track.unique_frame_count == track.observation_count == 1
    assert [r["reason"] for r in manager.log[-2:]] == ["duplicate_frame"] * 2


def test_incompatible_nearby_classes_keep_distinct_targets():
    manager = TargetLifecycle(LifecycleConfig())
    manager.update(frame(0, detection(cls=1)))
    manager.update(frame(1, detection(cls=2)))
    assert sorted(t.dominant_class for t in manager.tracks.values()) == [1, 2]
    assert all(t.unique_frame_count == 1 for t in manager.tracks.values())


def test_configured_class_pair_allows_association_and_records_both_classes():
    manager = TargetLifecycle(LifecycleConfig(compatible_class_pairs=((1, 2),)))
    manager.update(frame(0, detection(cls=1)))
    manager.update(frame(1, detection(cls=2)))
    track, = manager.tracks.values()
    assert set(track.class_evidence) == {1, 2}


def test_one_to_one_matches_in_a_frame():
    manager = TargetLifecycle(LifecycleConfig())
    manager.update(frame(0, detection(x=5.9), detection(x=6.2)))
    manager.update(frame(1, detection(x=6.18), detection(x=5.91)))
    assert [t.position[0] for t in manager.tracks.values()] == pytest.approx([5.905, 6.19])
    assert [t.unique_frame_count for t in manager.tracks.values()] == [2, 2]
    manager.update(frame(2, detection(x=5.88), detection(x=5.94), detection(x=6.21)))
    assert sorted(t.unique_frame_count for t in manager.tracks.values()) == [1, 3, 3]


def test_spatial_gate_keeps_distant_same_class_targets_separate():
    manager = TargetLifecycle(LifecycleConfig())
    manager.update(frame(0, detection(x=5)))
    manager.update(frame(1, detection(x=6)))
    assert len(manager.tracks) == 2


def test_time_gap_blocks_association_before_evidence_window_expires():
    manager = TargetLifecycle(LifecycleConfig())
    manager.update(frame(0, detection()))
    manager.update(frame(1, detection(), time=2.0))
    assert [t.unique_frame_count for t in manager.tracks.values()] == [1, 1]


def test_time_regression_is_logged_without_mutating_tracks():
    manager = TargetLifecycle(LifecycleConfig())
    manager.update(frame(1, detection(), time=1.0))
    manager.update(frame(2, detection(), time=0.8))
    track, = manager.tracks.values()
    assert track.unique_frame_count == 1
    assert manager.log[-1]["reason"] == "time_regression"
    assert manager.log[-1]["input_time_s"] == 0.8
    manager.update(frame(2, detection(), time=1.2))
    assert track.unique_frame_count == 2


def test_candidate_decays_on_empty_frames_and_old_evidence_cannot_revive_it():
    manager = TargetLifecycle(LifecycleConfig())
    manager.update(frame(0, detection()))
    original, = manager.tracks.values()
    manager.update(frame(1, time=1.0))
    assert 0 < original.class_evidence[2] < 0.9
    manager.update(frame(2, time=3.1))
    assert original.state == "decayed"
    assert original.class_evidence == {}
    assert original.evidence_timeline[-1]["reason"] == "observation_window_elapsed"
    manager.update(frame(3, detection(), time=3.2))
    assert [t.state for t in manager.tracks.values()] == ["decayed", "candidate"]
    assert [t.unique_frame_count for t in manager.tracks.values()] == [1, 1]


def test_evidence_floor_can_decay_candidate_inside_window():
    manager = TargetLifecycle(LifecycleConfig(evidence_half_life_s=0.1))
    manager.update(frame(0, detection()))
    manager.update(frame(1))
    track, = manager.tracks.values()
    assert track.state == "decayed"
    assert track.evidence_timeline[-1]["reason"] == "evidence_decayed"
    assert 0 < track.evidence_timeline[-1]["evidence"][2] < 0.15


def test_short_false_positive_does_not_create_task(open_map):
    sched = scheduler(open_map)
    assert sched.submit(frame(0, detection())) == []
    assert sched.submit(frame(1, detection())) == []
    assert sched.submit(frame(8)) == []
    assert sched.stats["tasks_created"] == 0


def test_confirmed_target_only_reinspected_after_actual_completion(open_map):
    sched = scheduler(open_map)
    task, = observe_three(sched)
    track, = sched.lifecycle.tracks.values()
    assert track.state == "confirmed" and track.task_id == task.task_id
    assert sched.next_task() is task
    assert sched.submit(frame(3, detection())) == []
    sched.start_task(task)
    assert track.state == "confirmed"
    assert sched.complete(TaskPoint.from_dict(task.to_dict()))
    assert track.state == "reinspected"
    assert not sched.complete(task)
    assert sched.submit(frame(4, detection())) == []
    assert track.observation_count == 5
    assert [r["kind"] for r in sched.lifecycle.log if r["kind"].startswith("task_")] == [
        "task_created", "task_started", "task_completed",
    ]


def test_confirmation_after_long_gap_reuses_previous_task_without_old_evidence(open_map):
    sched = scheduler(open_map)
    task, = observe_three(sched)
    assert sched.complete(task)
    assert observe_three(sched, first=20) == []
    first, second = sched.lifecycle.tracks.values()
    assert (first.state, second.state) == ("reinspected", "confirmed")
    assert second.unique_frame_count == 3 and second.task_id == task.task_id
    assert sched.stats["tasks_created"] == 1


@pytest.mark.parametrize("action,state", [("cancel", "cancelled"), ("timeout", "timed_out")])
def test_cancel_and_timeout_are_terminal_task_events_without_reinspection(open_map, action, state):
    sched = scheduler(open_map, task_timeout_s=1)
    task, = observe_three(sched)
    sched.start_task(task)
    if action == "cancel":
        assert sched.cancel_task(task, "operator_cancel")
    else:
        sched.submit(frame(4))
    first, = sched.lifecycle.tracks.values()
    assert first.state == "confirmed"
    assert sched.lifecycle.tasks[task.task_id]["state"] == state
    assert sched.lifecycle.log[-1]["kind"] == f"task_{state}"
    assert not sched.complete(task)
    assert sched.submit(frame(5, detection())) == []


def test_cache_replay_and_durable_task_key_are_idempotent(open_map, tmp_path):
    source, dataset, media = "simulation", "test", "corridor"
    frames = [CachedFrame(media, frame(
        i, detection(), event_id=observation_id(source, dataset, media, i),
    ), observation_station="station-a") for i in range(3)]
    cache = DetectionCache(source, dataset, "fixture", {}, frames)
    replay = CacheReplay(cache, media)
    history = str(tmp_path / "tasks.jsonl")
    first = InspectionScheduler(SchedulerConfig(
        confirmation_mode="target_lifecycle", target_lifecycle=LifecycleConfig(task_history_path=history),
    ), open_map, replay.stream_id)
    second = None
    for mode in ("first", "restart"):
        if mode == "restart":
            second = InspectionScheduler(first.cfg, open_map, replay.stream_id)
        current = first if second is None else second
        pipeline = InspectionPipeline(open_map, scheduler=current, replay=replay)
        for _ in range(2):
            for i in range(3):
                pipeline.process(Frame(frame_id=i))
    assert first.stats["tasks_created"] == 1
    assert second.stats["tasks_created"] == 0
    assert list(first.lifecycle.tracks) == list(second.lifecycle.tracks)
    assert next(iter(second.lifecycle.tracks.values())).observation_viewpoints == ["station-a"]
    assert len((tmp_path / "tasks.jsonl").read_text(encoding="utf-8").splitlines()) == 1


def test_same_input_produces_same_ids_order_and_log(open_map):
    def run():
        sched = scheduler(open_map)
        for i in range(3):
            sched.submit(frame(i, detection(x=6.4), detection(x=5.6)), (3.0, 6.0, 0.0))
        return list(sched.lifecycle.tracks), [t.to_dict() for t in sched.pending()], sched.lifecycle.log

    first = run()
    assert len(first[1]) == 2
    assert first == run()


def test_legacy_k_confirmation_still_counts_neighbors_without_class_gate(open_map):
    legacy = InspectionScheduler(SchedulerConfig(confirm_frames=2), open_map)
    new = scheduler(open_map, min_unique_frames=2)
    a, b = frame(0, detection(cls=1)), frame(1, detection(cls=2))
    assert legacy.cfg.confirmation_mode == "legacy_k_confirm"
    assert legacy.submit(a) == new.submit(a) == []
    assert len(legacy.submit(b)) == 1 and new.submit(b) == []


def test_missing_map_position_is_logged_without_creating_track(open_map):
    sched = scheduler(open_map)
    unlocated = replace(detection(), world_xy=None)
    for i in range(3):
        assert sched.submit(frame(i, unlocated)) == []
    assert not sched.lifecycle.tracks
    assert {r["reason"] for r in sched.lifecycle.log} == {"missing_or_invalid_map_position"}
    assert unlocated.world_xy is None


def test_unknown_truth_fields_do_not_affect_decisions(open_map):
    def run(inject_truth):
        sched = scheduler(open_map)
        for i in range(3):
            raw = frame(i, detection()).to_dict()
            if inject_truth:
                raw["true_target_id"] = f"inconsistent-{i}"
                raw["detections"][0].update(is_true_defect=False, truth_world_xy=[100, 200])
            sched.submit(DetectionEvent.from_dict(raw))
        return sched.lifecycle.log, [t.to_dict() for t in sched.pending()]
    assert run(True) == run(False)


def test_pipeline_tick_starts_and_completes_task_using_simulated_clock(open_map, tmp_path):
    sched = scheduler(open_map)
    bot = SimRobot(3, 6)
    ledger = tmp_path / "pipeline.jsonl"
    pipeline = InspectionPipeline(open_map, scheduler=sched, robot=bot, ledger_path=ledger,
                                  detector=lambda f: [detection()], dt=0.5)
    for _ in range(4):
        record = pipeline.tick()
    track, = sched.lifecycle.tracks.values()
    assert record.completed_task is not None and track.state == "reinspected"
    assert track.first_seen == 0.5 and track.last_seen == 2.0
    assert '"kind": "task_started"' in ledger.read_text(encoding="utf-8")
    assert '"kind": "task_completed"' in ledger.read_text(encoding="utf-8")
