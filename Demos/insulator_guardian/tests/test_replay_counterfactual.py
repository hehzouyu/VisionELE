from copy import deepcopy

import pytest

from scripts.replay_counterfactual import (Event, eligible_events, pick, stalled, verify_archived_state,
                                           verify_prefix)


def candidate(task, outbound, utility, *, over=False, returns=1):
    return dict(task_id=task, track_id=task, viewpoint_id="v", outbound_m=outbound,
                return_m=returns, baseline_m=1, over_path_budget=over,
                over_time_budget=False, U=utility, observation_duration_s=0.25,
                rotation_duration_s=0, reason="nonpositive_utility" if utility <= 0 else "lower_rank")


def test_choices_preserve_hard_budget_and_expired_window():
    rows = [candidate("far", 3, -0.2), candidate("near", 1, -0.3),
            candidate("over", 0.1, -0.05, over=True), candidate("blocked", 0.1, -0.07, returns=None)]
    tasks = {r["task_id"]: {"created_s": 0} for r in rows}
    assert pick("force_once", rows, tasks, 5, 1, 20, 30) == 0
    assert pick("nearest_once", rows, tasks, 5, 1, 20, 30) == 1
    assert pick("window_once", rows, tasks, 5, 1, 20, 30) == 0
    assert pick("window_once", rows, tasks, 19.9, 1, 20, 30) is None


def test_admission_keeps_earliest_hard_eligible_skip_without_truth():
    rows = [candidate("a", 1, -0.1), candidate("b", 2, -0.3)]
    journal = [dict(type="revisit_dispatch", step=i, candidates=rows, selected_candidate_index=None)
               for i in (6, 9)]
    assert eligible_events(journal, 0.24) == [Event("A", 6, "a")]
    assert stalled([(2, 0, 0)] * 9, (0, 0), 0.24)
    assert not stalled([(2, 0, 0)] * 8 + [(1.9, 0, 0)], (0, 0), 0.24)
    assert not stalled([(0.1, 0, 0)] * 9, (0, 0), 0.24)


def test_prefix_and_archived_checkpoint_reject_drift():
    archived = [{"type": "run_start", "initial_pose": [0, 0, 0], "step": 0},
                {"type": "target_lifecycle", "kind": "observation", "step": 1},
                {"type": "target_lifecycle", "kind": "task_created", "task_id": "t", "step": 1},
                {"type": "trajectory", "pose": [0.1, 0, 0], "step": 1}]
    state = {"pose": [0.1, 0, 0], "defect_tasks": [{"task_id": "t"}],
             "task_states": {"t": {"state": "created"}}, "reserved": [0, 0]}
    verify_archived_state(archived, state, 2)
    state["reserved"] = [1, 0]
    with pytest.raises(ValueError, match="budget ledger"):
        verify_archived_state(archived, state, 2)
    branch = deepcopy(archived)
    branch[-1]["pose"][0] = 9
    verify_prefix(branch, archived, before=1)
    with pytest.raises(ValueError, match="trajectory"):
        verify_prefix(branch, archived, before=2)
