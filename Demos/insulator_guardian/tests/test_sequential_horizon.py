"""Correctness and exact brute-force optimality tests for the finite-horizon planner."""
from __future__ import annotations

from itertools import permutations
import math
import random

import pytest

from src.decision.sequential_belief import BeliefTarget
from src.decision.sequential_horizon import (
    SequentialHorizonConfig,
    plan_sequential_horizon,
    preposterior_branches,
    sequence_preposterior_risk,
    target_pre_revisit_risk,
)
from src.decision.sequential_revisit import (
    SequentialRiskConfig,
    SequentialViewpoint,
    rank_sequential_revisits,
)
from src.integration.schema import TaskPoint


def _make_target(tid: str, xy: tuple[float, float], p_exist: float, std_m: float, cls: int = 2) -> BeliefTarget:
    p = min(1.0 - 1e-6, max(1e-6, p_exist))
    lo = math.log(p / (1.0 - p))
    var = (std_m ** 2) / 2.0  # trace(cov) = std_m^2
    t = BeliefTarget(
        track_id=tid,
        position=xy,
        covariance=((var, 0.0), (0.0, var)),
        first_seen=0.0,
        last_seen=1.0,
        existence_log_odds=lo,
        state="confirmed",
        _class_totals={cls: 1.0},
    )
    return t


def _euclid(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _independent_brute_force_optimal(
    targets: list[BeliefTarget],
    views: list[SequentialViewpoint],
    start: tuple[float, float],
    anchor: tuple[float, float] | None,
    route_dist,
    cfg: SequentialHorizonConfig,
    speed: float,
) -> float:
    """Completely independent brute-force reference enumerator using itertools.permutations."""
    by_tid = {t.track_id: t for t in targets}
    baseline = route_dist(start, anchor) if anchor is not None else 0.0
    best_obj = sum(target_pre_revisit_risk(t, cfg) for t in targets)  # length 0 (no_dispatch)
    per_step = cfg.observation_duration + cfg.rotation_duration

    for m in range(1, min(cfg.horizon, len(targets)) + 1):
        for seq in permutations(views, m):
            tids = tuple(v.target.track_id for v in seq)
            if len(set(tids)) != m:
                continue
            pts = [start] + [v.task.xy for v in seq] + ([anchor] if anchor is not None else [])
            hops = [route_dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]
            if any(h is None for h in hops) or baseline is None:
                continue
            add_path = max(0.0, sum(hops) - baseline)
            add_time = add_path / speed + m * per_step
            if cfg.path_budget is not None and add_path > cfg.path_budget + 1e-12:
                continue
            if cfg.time_budget is not None and add_time > cfg.time_budget + 1e-12:
                continue
            # Independent expectation: sum of unvisited pre-risk + sum of visited expected post-risk + m*c_obs
            visited = set(tids)
            obj = sum(target_pre_revisit_risk(t, cfg) for tid, t in by_tid.items() if tid not in visited)
            for tid in tids:
                b1, b0 = preposterior_branches(by_tid[tid], cfg)
                obj += b1["prob"] * b1["terminal_risk"] + b0["prob"] * b0["terminal_risk"] + cfg.revisit_obs_cost
            if obj < best_obj:
                best_obj = obj
    return best_obj


def test_1_zero_budget_must_select_no_dispatch():
    t1 = _make_target("trk-1", (4.0, 2.0), p_exist=0.55, std_m=0.35)
    v1 = SequentialViewpoint("vp-1", TaskPoint(3.0, 2.0, 0.0, "defect_revisit", "tsk-1"), t1)
    for cfg in (
        SequentialHorizonConfig(path_budget=0.0, time_budget=20.0),
        SequentialHorizonConfig(path_budget=20.0, time_budget=0.0),
    ):
        winner, log = plan_sequential_horizon(
            config=cfg, viewpoints=[v1], start=(0.0, 0.0), anchor=(6.0, 0.0),
            route_distance=_euclid, speed=1.0, now=1.0, reserved_path=0.0, reserved_time=0.0,
        )
        assert winner is None
        assert log["selected_action"] == "no_dispatch"
        assert log["selected_sequence"] == []


def test_2_unreachable_target_excluded_from_legal_sequences():
    t_reach = _make_target("trk-reach", (3.0, 1.0), p_exist=0.60, std_m=0.30)
    t_unreach = _make_target("trk-unreach", (99.0, 99.0), p_exist=0.50, std_m=0.50)
    v_reach = SequentialViewpoint("vp-r", TaskPoint(3.0, 0.5, 0.0, "defect_revisit", "tsk-r"), t_reach)
    v_unreach = SequentialViewpoint("vp-u", TaskPoint(99.0, 99.0, 0.0, "defect_revisit", "tsk-u"), t_unreach)

    def dist_with_wall(a, b):
        if a[0] > 50 or b[0] > 50:
            return None
        return _euclid(a, b)

    winner, log = plan_sequential_horizon(
        config=SequentialHorizonConfig(path_budget=15.0, time_budget=30.0),
        viewpoints=[v_reach, v_unreach], start=(0.0, 0.0), anchor=(6.0, 0.0),
        route_distance=dist_with_wall, speed=1.0, now=1.0, reserved_path=0.0, reserved_time=0.0,
    )
    assert winner is not None
    assert winner.target.track_id == "trk-reach"
    assert all(step["track_id"] != "trk-unreach" for step in log["selected_sequence"])
    assert any(c["track_id"] == "trk-unreach" and c["action"] == "abandon_unreachable" for c in log["candidates"])


def test_3_all_preposterior_branch_probabilities_sum_to_one():
    cfg = SequentialHorizonConfig()
    targets = {
        "t1": _make_target("t1", (2.0, 1.0), 0.35, 0.30),
        "t2": _make_target("t2", (4.0, 1.0), 0.65, 0.40),
        "t3": _make_target("t3", (6.0, 1.0), 0.82, 0.25),
    }
    for seq in ((), ("t1",), ("t1", "t2"), ("t1", "t2", "t3")):
        res = sequence_preposterior_risk(targets, seq, cfg)
        assert res["branch_count"] == 2 ** len(seq)
        assert math.isclose(res["branch_prob_sum"], 1.0, rel_tol=0.0, abs_tol=1e-12)


def test_4_exact_match_with_independent_brute_force_enumerator():
    rng = random.Random(20261204)
    for trial in range(10):
        k_targets = rng.randint(3, 5)
        targets = []
        views = []
        for i in range(k_targets):
            xy = (rng.uniform(1.0, 9.0), rng.uniform(1.0, 7.0))
            t = _make_target(f"trk-{i}", xy, rng.uniform(0.25, 0.90), rng.uniform(0.10, 0.55))
            targets.append(t)
            views.append(SequentialViewpoint(f"vp-{i}", TaskPoint(xy[0], xy[1], 0.0, "defect_revisit", f"tsk-{i}"), t))

        cfg = SequentialHorizonConfig(
            horizon=3,
            max_targets=6,
            max_viewpoints_per_target=1,
            path_budget=rng.uniform(4.0, 14.0),
            time_budget=rng.uniform(10.0, 30.0),
        )
        start = (0.5, 0.5)
        anchor = (9.5, 4.0)
        speed = 0.7
        _, log = plan_sequential_horizon(
            config=cfg, viewpoints=views, start=start, anchor=anchor,
            route_distance=_euclid, speed=speed, now=5.0, reserved_path=0.0, reserved_time=0.0,
        )
        bf_opt = _independent_brute_force_optimal(targets, views, start, anchor, _euclid, cfg, speed)
        assert math.isclose(log["expected_terminal_bayes_risk"], bf_opt, rel_tol=0.0, abs_tol=1e-9), (
            f"trial {trial}: planner={log['expected_terminal_bayes_risk']} vs brute_force={bf_opt}"
        )


def test_5_same_target_evidence_never_double_counted():
    cfg = SequentialHorizonConfig()
    targets = {"t1": _make_target("t1", (2.0, 1.0), 0.55, 0.35)}
    with pytest.raises(ValueError, match="duplicate track_id"):
        sequence_preposterior_risk(targets, ("t1", "t1"), cfg)

    # Even when multiple viewpoints belong to the same target, selected_sequence has unique track_ids
    v1a = SequentialViewpoint("vp-a", TaskPoint(1.5, 1.0, 0.0, "defect_revisit", "tsk-1"), targets["t1"])
    v1b = SequentialViewpoint("vp-b", TaskPoint(2.5, 1.0, 0.0, "defect_revisit", "tsk-1"), targets["t1"])
    _, log = plan_sequential_horizon(
        config=cfg, viewpoints=[v1a, v1b], start=(0.0, 0.0), anchor=(5.0, 0.0),
        route_distance=_euclid, speed=1.0, now=1.0, reserved_path=0.0, reserved_time=0.0,
    )
    seq_tids = [s["track_id"] for s in log["selected_sequence"]]
    assert len(seq_tids) == len(set(seq_tids)) == 1


def test_6_opportunity_cost_far_uncertain_vs_two_near_targets():
    """One far high-uncertainty target has larger single-step delta_R, but consumes almost all budget.
    Two near targets fit together within the budget and yield higher total sequence risk reduction."""
    t_far = _make_target("trk-far", (5.0, 5.5), p_exist=0.58, std_m=0.50)
    t_n1 = _make_target("trk-near1", (3.0, 1.2), p_exist=0.68, std_m=0.35)
    t_n2 = _make_target("trk-near2", (6.0, 1.2), p_exist=0.68, std_m=0.35)

    v_far = SequentialViewpoint("vp-far", TaskPoint(5.0, 5.5, 0.0, "defect_revisit", "tsk-far"), t_far)
    v_n1 = SequentialViewpoint("vp-n1", TaskPoint(3.0, 1.2, 0.0, "defect_revisit", "tsk-n1"), t_n1)
    v_n2 = SequentialViewpoint("vp-n2", TaskPoint(6.0, 1.2, 0.0, "defect_revisit", "tsk-n2"), t_n2)

    start = (0.0, 0.0)
    anchor = (9.0, 0.0)
    # baseline = 9.0; far alone adds ~5.0 m; near1+near2 together add ~0.6 m; budget = 5.5 m
    # Under budget 5.5 m: far+near1 exceeds 5.5 m, while near1+near2 easily fits!
    risk_cfg = SequentialRiskConfig(path_budget=5.5, time_budget=25.0)
    hor_cfg = SequentialHorizonConfig(horizon=3, max_targets=6, path_budget=5.5, time_budget=25.0)

    w_1step, _ = rank_sequential_revisits(
        config=risk_cfg, viewpoints=[v_far, v_n1, v_n2], start=start, anchor=anchor,
        route_distance=_euclid, speed=1.0, now=1.0, reserved_path=0.0, reserved_time=0.0,
    )
    w_hor, log_hor = plan_sequential_horizon(
        config=hor_cfg, viewpoints=[v_far, v_n1, v_n2], start=start, anchor=anchor,
        route_distance=_euclid, speed=1.0, now=1.0, reserved_path=0.0, reserved_time=0.0,
    )
    assert w_1step is not None and w_1step.target.track_id == "trk-far"
    assert w_hor is not None and w_hor.target.track_id in {"trk-near1", "trk-near2"}
    assert len(log_hor["selected_sequence"]) == 2
    assert {s["track_id"] for s in log_hor["selected_sequence"]} == {"trk-near1", "trk-near2"}


def test_7_deterministic_identical_plan_on_same_input():
    t1 = _make_target("trk-1", (3.0, 2.0), 0.62, 0.30)
    t2 = _make_target("trk-2", (6.0, 2.0), 0.62, 0.30)
    v1 = SequentialViewpoint("vp-1", TaskPoint(3.0, 2.0, 0.0, "defect_revisit", "tsk-1"), t1)
    v2 = SequentialViewpoint("vp-2", TaskPoint(6.0, 2.0, 0.0, "defect_revisit", "tsk-2"), t2)
    cfg = SequentialHorizonConfig(horizon=3, path_budget=12.0, time_budget=25.0)
    w1, l1 = plan_sequential_horizon(
        config=cfg, viewpoints=[v1, v2], start=(0.0, 0.0), anchor=(9.0, 0.0),
        route_distance=_euclid, speed=0.8, now=2.0, reserved_path=0.0, reserved_time=0.0,
    )
    w2, l2 = plan_sequential_horizon(
        config=cfg, viewpoints=[v2, v1], start=(0.0, 0.0), anchor=(9.0, 0.0),
        route_distance=_euclid, speed=0.8, now=2.0, reserved_path=0.0, reserved_time=0.0,
    )
    assert w1.task.task_id == w2.task.task_id
    assert l1["selected_sequence"] == l2["selected_sequence"]
    assert l1["expected_terminal_bayes_risk"] == l2["expected_terminal_bayes_risk"]
    assert l1["legal_sequences_evaluated"] == l2["legal_sequences_evaluated"]
