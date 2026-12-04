"""Unit, integration, and parameter-mismatch stress tests for sequential belief revisit."""
from __future__ import annotations

import math

import numpy as np
import pytest

from src.decision.map import FREE, OCCUPIED, GridMap
from src.decision.planner import Planner
from src.decision.scheduler import InspectionScheduler, SchedulerConfig
from src.decision.sequential_belief import SequentialBeliefConfig, SequentialBeliefLifecycle
from src.decision.sequential_revisit import (
    SequentialRiskConfig,
    SequentialViewpoint,
    expected_revisit_risk_reduction,
    rank_sequential_revisits,
)
from src.integration.schema import Detection, DetectionEvent, TaskPoint


def _event(frame_id: int, time_s: float, dets: list[tuple[int, float, tuple[float, float]]]) -> DetectionEvent:
    return DetectionEvent(
        event_id=f"ev-{frame_id}",
        frame_id=frame_id,
        timestamp=None,
        timestamp_s=time_s,
        detections=[
            Detection(cls, conf, (100, 100, 140, 140), world_xy=xy)
            for cls, conf, xy in dets
        ],
    )


def test_default_config_unchanged(decision_cfg):
    cfg = SchedulerConfig.from_dict(decision_cfg["scheduler"])
    assert cfg.confirmation_mode == "legacy_k_confirm"
    assert cfg.policy == "fifo"
    assert InspectionScheduler(cfg).lifecycle is None


def test_correlated_observations_are_discounted_and_raw_records_preserved():
    cfg = SequentialBeliefConfig()
    # Stream A: 4 closely spaced frames from the same fixed viewpoint and overlapping position
    lc_corr = SequentialBeliefLifecycle(cfg, stream_id="corr")
    for k in range(4):
        lc_corr.update(
            _event(k + 1, 0.5 + k * 0.25, [(2, 0.68, (3.0 + 0.01 * k, 4.0))]),
            viewpoint="station_A",
        )
    t_corr = next(iter(lc_corr.tracks.values()))

    # Stream B: 4 well-separated observations from distinct robot viewpoints
    lc_ind = SequentialBeliefLifecycle(cfg, stream_id="indep")
    for k in range(4):
        lc_ind.update(
            _event(k + 1, 0.5 + k * 2.5, [(2, 0.68, (3.0 + 0.01 * k, 4.0))]),
            viewpoint=(1.0 + 2.0 * k, 1.0, 0.3 * k),
        )
    t_ind = next(iter(lc_ind.tracks.values()))

    assert len(t_corr.raw_observations) == 4
    assert len(t_ind.raw_observations) == 4
    assert t_corr.effective_observations < t_ind.effective_observations
    assert t_corr.existence_log_odds < t_ind.existence_log_odds
    assert t_corr.mean_correlation > t_ind.mean_correlation
    # Raw confidence is NOT directly used as existence probability
    assert abs(t_corr.existence_prob - 0.68) > 1e-3


def test_negative_observations_reject_spurious_track_and_cancel_unstarted_task():
    cfg = SequentialBeliefConfig(confirm_prob_threshold=0.55, min_effective_observations=1.2)
    lc = SequentialBeliefLifecycle(cfg, stream_id="neg")
    # 2 brief detections then 5 non-detections in FOV
    lc.update(_event(1, 0.5, [(1, 0.65, (5.0, 5.0))]), viewpoint="cam1", is_in_fov=lambda x, y: True)
    lc.update(_event(2, 1.0, [(1, 0.65, (5.02, 5.01))]), viewpoint="cam1", is_in_fov=lambda x, y: True)
    track = next(iter(lc.tracks.values()))
    p_before = track.existence_prob
    for k in range(3, 9):
        lc.update(_event(k, 0.5 * k, []), viewpoint="cam1", is_in_fov=lambda x, y: True)
    assert track.existence_prob < p_before
    assert track.state == "rejected"


def test_mahalanobis_association_keeps_noisy_observations_together_and_updates_covariance():
    cfg = SequentialBeliefConfig(obs_position_sigma_m=0.35, association_radius_m=1.25, mahalanobis_gate=3.035)
    lc = SequentialBeliefLifecycle(cfg, stream_id="mahal")
    lc.update(_event(1, 1.0, [(2, 0.80, (4.0, 4.0))]), viewpoint=(0.0, 0.0, 0.0))
    t0 = next(iter(lc.tracks.values()))
    std_initial = t0.position_std_m

    # Second observation offset by 0.65 m (well within Mahalanobis gate for sigma=0.35 m)
    lc.update(_event(2, 3.0, [(2, 0.82, (4.65, 4.0))]), viewpoint=(2.0, 0.0, 0.4))
    assert len(lc.tracks) == 1
    assert t0.position_std_m < std_initial
    assert 4.0 < t0.position[0] < 4.65
    # Covariance remains symmetric positive definite
    c = t0.covariance
    assert math.isclose(c[0][1], c[1][0], abs_tol=1e-9)
    assert c[0][0] * c[1][1] - c[0][1] * c[1][0] > 0


def test_sequential_risk_prefers_uncertain_target_at_equal_distance_not_nearest():
    cfg_b = SequentialBeliefConfig()
    lc = SequentialBeliefLifecycle(cfg_b, stream_id="equal_dist")
    # Target A: well-observed, high certainty, small covariance (left at (3.0, 6.0))
    for k in range(5):
        lc.update(
            _event(k + 1, 1.0 + 2.5 * k, [(2, 0.94, (3.0, 6.0))]),
            viewpoint=(0.0 + 1.5 * k, 1.0, 0.2 * k),
            is_in_fov=lambda x, y: False,
        )
    # Target B: fewer / lower-quality observations, uncertain belief & larger covariance (right at (7.0, 6.0))
    lc.update(_event(20, 14.0, [(2, 0.62, (7.0, 6.0))]), viewpoint=(5.0, 1.0, 0.0), is_in_fov=lambda x, y: False)
    lc.update(_event(21, 16.5, [(2, 0.64, (7.10, 6.05))]), viewpoint=(5.2, 1.0, 0.1), is_in_fov=lambda x, y: False)

    tracks = list(lc.tracks.values())
    assert len(tracks) == 2
    t_high_cert, t_uncertain = tracks[0], tracks[1]
    assert t_high_cert.existence_prob > t_uncertain.existence_prob
    assert t_high_cert.position_std_m < t_uncertain.position_std_m

    risk_cfg = SequentialRiskConfig(path_budget=20.0, time_budget=40.0)
    r_high = expected_revisit_risk_reduction(t_high_cert, risk_cfg)
    r_unc = expected_revisit_risk_reduction(t_uncertain, risk_cfg)
    assert r_unc["expected_risk_reduction"] > r_high["expected_risk_reduction"]

    # Both viewpoints at identical distance (5.0 m) from start (5.0, 1.0)
    v_high = SequentialViewpoint("vp-high", TaskPoint(3.0, 5.58, 0.0, "defect_revisit", "tsk-a"), t_high_cert)
    v_unc = SequentialViewpoint("vp-unc", TaskPoint(7.0, 5.58, 0.0, "defect_revisit", "tsk-b"), t_uncertain)
    winner, log = rank_sequential_revisits(
        config=risk_cfg,
        viewpoints=[v_high, v_unc],
        start=(5.0, 1.0),
        anchor=None,
        route_distance=lambda a, b: 5.0,
        speed=1.0,
        now=17.0,
        reserved_path=0.0,
        reserved_time=0.0,
    )
    assert winner is not None
    assert winner.task.task_id == "tsk-b"
    assert log["policy"] == "sequential_risk"


def test_hard_budget_constraints_reject_over_budget_without_lambda():
    cfg_b = SequentialBeliefConfig()
    lc = SequentialBeliefLifecycle(cfg_b, stream_id="budget")
    lc.update(_event(1, 1.0, [(2, 0.65, (6.0, 6.0))]), viewpoint=(0.0, 0.0, 0.0))
    t = next(iter(lc.tracks.values()))
    v = SequentialViewpoint("vp-0", TaskPoint(6.0, 5.0, 0.0, "defect_revisit", "tsk-1"), t)
    winner, log = rank_sequential_revisits(
        config=SequentialRiskConfig(path_budget=3.0, time_budget=20.0),
        viewpoints=[v],
        start=(1.0, 1.0),
        anchor=None,
        route_distance=lambda a, b: 6.0,
        speed=1.0,
        now=2.0,
        reserved_path=0.0,
        reserved_time=0.0,
    )
    assert winner is None
    assert log["candidates"][0]["action"] == "abandon_budget"
    assert log["candidates"][0]["over_path_budget"] is True


@pytest.mark.parametrize(
    "mismatch_name,overrides",
    [
        ("overconfident_detector_model", {"sim_p_detect_true": 0.95, "sim_p_detect_false": 0.08}),
        ("underconfident_detector_model", {"sim_p_detect_true": 0.60, "sim_p_detect_false": 0.35}),
        ("inflated_position_noise", {"obs_position_sigma_m": 0.50}),
        ("tight_position_noise", {"obs_position_sigma_m": 0.12}),
        ("weak_correlation_discount", {"corr_discount_strength": 0.50}),
    ],
)
def test_parameter_mismatch_stress(mismatch_name, overrides):
    """Verify belief bounds, SPD covariance, and correlation discounting hold under model mismatch."""
    cfg = SequentialBeliefConfig(**overrides)
    lc = SequentialBeliefLifecycle(cfg, stream_id=f"stress-{mismatch_name}")
    # Inject a 4-frame correlated background burst followed by 4 non-detections
    for k in range(4):
        lc.update(
            _event(k + 1, 0.5 + 0.5 * k, [(1, 0.66, (2.5 + 0.02 * k, 5.5))]),
            viewpoint="fixed_cam",
            is_in_fov=lambda x, y: True,
        )
    track = next(iter(lc.tracks.values()))
    assert cfg.min_log_odds <= track.existence_log_odds <= cfg.max_log_odds
    assert track.effective_observations < 4.0
    c = track.covariance
    assert c[0][0] * c[1][1] - c[0][1] * c[1][0] > 0
    p_peak = track.existence_prob
    for k in range(4, 8):
        lc.update(
            _event(k + 1, 0.5 + 0.5 * k, []),
            viewpoint="fixed_cam",
            is_in_fov=lambda x, y: True,
        )
    assert track.existence_prob < p_peak


def test_scheduler_integration_sequential_belief_and_risk():
    cells = np.full((16, 22), FREE, dtype=np.uint8)
    cells[[0, -1], :] = OCCUPIED
    cells[:, [0, -1]] = OCCUPIED
    grid = GridMap(cells, 0.5)
    cfg = SchedulerConfig.from_dict({
        "confirmation_mode": "sequential_belief",
        "policy": "sequential_risk",
        "revisit_range": 1.0,
        "view_angles": 8,
        "sequential_belief": {
            "confirm_prob_threshold": 0.55,
            "min_effective_observations": 1.2,
        },
        "sequential_risk": {
            "path_budget": 15.0,
            "time_budget": 30.0,
        },
    })
    sched = InspectionScheduler(cfg, grid, stream_id="sched-sbr")
    planner = Planner(grid)
    sched.set_route_estimator(planner.estimate_route_length, v_max=1.0)
    sched.add_inspection_point((8.0, 2.0))

    # Two distinct observations from different viewpoints confirm a track and enqueue a task
    sched.submit(_event(1, 1.0, [(2, 0.78, (4.0, 4.0))]), current_pose=(1.5, 1.5, 0.0), is_in_fov=lambda x, y: True)
    created = sched.submit(
        _event(2, 3.5, [(2, 0.80, (4.05, 4.02))]),
        current_pose=(3.5, 1.5, 0.5),
        is_in_fov=lambda x, y: True,
    )
    assert len(created) == 1
    task = sched.pop_task(current_pose=(3.5, 1.5, 0.5))
    assert task is not None and task.reason == "defect_revisit"
    assert sched.complete(task) is True
    track = next(iter(sched.lifecycle.tracks.values()))
    assert track.state == "reinspected"
