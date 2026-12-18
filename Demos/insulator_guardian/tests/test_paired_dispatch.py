from copy import deepcopy

from scripts.run_paired_dispatch import create_protocol
from src.decision.scheduler import InspectionScheduler, SchedulerConfig
from src.integration.paired_dispatch import digest, method_config, metrics_from_journal, scene_inputs, simulate
from src.integration.schema import Detection, DetectionEvent


def test_pair_inputs_are_stable_and_correlated_false_observations_persist():
    protocol = create_protocol()
    public, private = scene_inputs(protocol, "correlated_fp", 71)
    assert (public, private) == scene_inputs(protocol, "correlated_fp", 71)
    assert digest(public) != digest(scene_inputs(protocol, "correlated_fp", 83)[0])
    assert not {"truth", "observation_provenance"} & public.keys()
    bursts = {}
    for step, labels in private["observation_provenance"].items():
        for label in labels:
            if label.startswith("burst-"):
                bursts.setdefault(label, []).append(int(step))
    assert any(len(ticks) >= 2 for ticks in bursts.values())
    for ticks in bursts.values():
        assert all(b - a == protocol["mission"]["observation_period_steps"] for a, b in zip(ticks, ticks[1:]))


def test_routed_legacy_baselines_confirm_at_different_frame_counts(open_map):
    protocol = create_protocol()
    for method, need in (("B1", 1), ("B2", 2)):
        scheduler = InspectionScheduler(SchedulerConfig.from_dict(method_config(protocol, {}, method)), open_map)
        detection = Detection(2, .85, (10, 10, 20, 20), world_xy=(4, 4))
        for i in range(need):
            tasks = scheduler.submit(DetectionEvent(str(i), i, None, [detection], i * .2))
            assert bool(tasks) == (i + 1 == need)
        task, = tasks
        assert scheduler.lifecycle.tasks[task.task_id]["state"] == "created"
        assert not scheduler.complete(task)


def test_ablation_changes_only_its_prespecified_configuration():
    protocol = create_protocol()
    base = method_config(protocol, {}, "B4")
    for method, section, param, value in (
        ("A1", "target_lifecycle", "temporal_decay", False),
        ("A2", "target_lifecycle", "association_mode", "fixed_cells"),
        ("A3", "utility", "lambda_path", 0.0),
    ):
        expected = deepcopy(base)
        expected[section][param] = value
        assert method_config(protocol, {}, method) == expected


def test_fixed_patrol_keeps_undefined_metrics_and_simulator_replays():
    protocol = create_protocol()
    public, private = scene_inputs(protocol, "low_error", 71)
    journal, _ = simulate(protocol, public, "B0")
    assert digest(journal) == digest(simulate(protocol, public, "B0")[0])
    row = metrics_from_journal(protocol, journal, private["truth"])
    assert row["true_revisit_rate"] == 0 and row["true_missed_confirmation_rate"] == 1
    assert row["confirmation_delay_s"] is None and row["path_per_true_revisit_m"] is None
    assert row["tasks_created"] == row["ghost_completed"] == 0


def test_evaluator_separates_repeat_completions_ghosts_and_contact_episodes():
    protocol = create_protocol()
    truth = [{"id": "x", "class_id": 2, "position": [1, 1], "first_opportunity_s": .5},
             {"id": "y", "class_id": 1, "position": [4, 4], "first_opportunity_s": .5}]
    rows = [
        {"type": "run_start", "initial_pose": [0, 0, 0]},
        {"type": "target_lifecycle", "kind": "transition", "new_state": "confirmed",
         "old_state": "candidate", "class_id": 2, "position": [1, 1], "time_s": .8},
    ]
    for i in range(3):
        rows.extend([
            {"type": "target_lifecycle", "kind": "task_created", "task_id": str(i),
             "position": [1, 1] if i < 2 else [3, 2], "class_id": 2},
            {"type": "target_lifecycle", "kind": "task_completed", "task_id": str(i), "time_s": 3},
        ])
    rows.extend([{"type": "trajectory", "pose": [1, 0, 0], "clearance_m": .2, "contact": True},
                 {"type": "trajectory", "pose": [2, 0, 0], "clearance_m": .1, "contact": True},
                 {"type": "run_end", "time_s": 5, "pending_tasks": 0, "stop_reason": "test"}])
    metrics = metrics_from_journal(protocol, rows, truth)
    assert metrics["true_revisit_rate"] == .5 and metrics["true_missed_confirmation_rate"] == .5
    assert metrics["true_first_completions"] == metrics["true_repeat_completions"] == 1
    assert metrics["ghost_created"] == metrics["ghost_completed"] == 1
    assert metrics["collisions"] == 1 and metrics["path_per_true_revisit_m"] == 2
