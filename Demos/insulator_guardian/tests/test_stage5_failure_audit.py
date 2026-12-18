from copy import deepcopy

import pytest

from scripts.audit_stage5_failure import classify_failure, nearest_truth, pure_origin, reconstruct
from scripts.run_paired_dispatch import create_protocol
from scripts.run_stage6_development import arm_protocol, validate_seeds
from src.integration.paired_dispatch import scene_inputs, simulate


def test_position_assessment_does_not_trust_track_identity():
    truths = [{"id": "defect", "class_id": 2, "position": [0, 0]}]
    row = {"track_id": "defect", "class_id": 2, "position": [0.82, 0]}
    assert nearest_truth(row, truths, .72) == (None, .82)
    assert pure_origin(["defect", "defect"], {"defect"}) == ("single_true_source", "defect")
    assert pure_origin(["defect", "burst-1"], {"defect"}) == ("mixed_sources", None)
    assert pure_origin(["burst-1"], {"defect"}) == ("background_only", None)


def test_audit_does_not_conflate_skip_timeout_and_completion():
    task = {"started": None, "arrival": None, "completed": None,
            "reasons": {"nonpositive_utility": 3}, "terminal_reason": "stage_limit"}
    assert classify_failure(task, "stage_limit") == "nonpositive_utility_skip"
    assert classify_failure(dict(task, started=3), "stage_limit") == "started_navigation_at_runtime_cap"
    assert classify_failure(dict(task, started=3, arrival=9), "stage_limit") == "arrival_without_finished_dwell"
    assert classify_failure(dict(task, started=3, completed=10), "stage_limit") == "completed"


def test_development_variants_are_single_factor_and_seeds_cannot_overlap():
    baseline = create_protocol()
    expected = deepcopy(baseline)
    expected["mission"]["max_steps"] = 240
    assert arm_protocol(baseline, {"mission": {"max_steps": 240}}) == expected
    assert baseline["mission"]["max_steps"] == 120
    validate_seeds([71, 83, 401], baseline["evaluation_seeds"], [6101])
    with pytest.raises(ValueError, match="disjoint"):
        validate_seeds([71, 3101], baseline["evaluation_seeds"], [6101])


def test_development_trace_reconciles_and_audit_flags_corrupt_dispatch():
    protocol = create_protocol()
    public, private = scene_inputs(protocol, "low_error", 71)
    journal, _ = simulate(protocol, public, "B4")
    context = {"scenario": "low_error", "seed": 71, "method": "B4"}
    report = reconstruct(deepcopy(journal), public, private, protocol, context)
    assert not any(report[4].values())
    dispatch = next(row for row in journal
                    if row["type"] == "revisit_dispatch" and row["selected_candidate_index"] is not None)
    step = next(row for row in journal if row["type"] == "trajectory" and row["step"] == dispatch["step"])
    step["task"]["x"] += 0.01
    assert reconstruct(journal, public, private, protocol, context)[4]["selected_execution_mismatch"] == 1
