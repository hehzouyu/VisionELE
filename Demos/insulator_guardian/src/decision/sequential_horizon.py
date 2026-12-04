"""Exact finite-horizon sequential revisit planner (H <= 3, K <= 6).

Fixes the single-step VoI opportunity-cost limitation by enumerating all legal
revisit action sequences (including no_dispatch) under HARD total path and time
budgets, minimizing expected terminal total Bayes misjudgment risk via exact
preposterior observation branching. No lambda path/time weights are used.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from itertools import product
import math
import time

from .sequential_belief import BeliefTarget
from .sequential_revisit import (
    RouteDistance,
    SequentialRiskConfig,
    SequentialViewpoint,
    XY,
    terminal_bayes_risk,
)


@dataclass(frozen=True)
class SequentialHorizonConfig(SequentialRiskConfig):
    """Exact finite-horizon planning parameters (inherits risk & hard budget fields)."""
    horizon: int = 3
    max_targets: int = 6
    max_viewpoints_per_target: int = 2

    def __post_init__(self) -> None:
        super().__post_init__()
        if type(self.horizon) is not int or not 1 <= self.horizon <= 3:
            raise ValueError("horizon must be an integer in [1, 3]")
        if type(self.max_targets) is not int or not 1 <= self.max_targets <= 6:
            raise ValueError("max_targets must be an integer in [1, 6]")
        if type(self.max_viewpoints_per_target) is not int or self.max_viewpoints_per_target < 1:
            raise ValueError("max_viewpoints_per_target must be an integer >= 1")


def target_pre_revisit_risk(target: BeliefTarget, cfg: SequentialRiskConfig) -> float:
    """Expected misjudgment risk of a target if NOT revisited."""
    p = target.existence_prob
    r_term, _ = terminal_bayes_risk(p, cfg.false_dispatch_cost, cfg.missed_defect_cost)
    r_loc = p * cfg.localization_risk_cost * min(1.0, target.position_std_m / cfg.localization_ref_std_m)
    return r_term + r_loc


def preposterior_branches(target: BeliefTarget, cfg: SequentialRiskConfig) -> tuple[dict, dict]:
    """Return the two exact preposterior observation branches (Y=1, Y=0) for one target revisit."""
    p = min(1.0, max(0.0, float(target.existence_prob)))
    pd = cfg.revisit_p_detect_true
    pf = cfg.revisit_p_detect_false
    p_y1 = p * pd + (1.0 - p) * pf
    p_y0 = 1.0 - p_y1

    p_post_1 = (p * pd) / p_y1 if p_y1 > 1e-12 else p
    p_post_0 = (p * (1.0 - pd)) / p_y0 if p_y0 > 1e-12 else p
    post_std = cfg.revisit_loc_std_factor * target.position_std_m
    loc_factor = cfg.localization_risk_cost * min(1.0, post_std / cfg.localization_ref_std_m)

    r_term_1, _ = terminal_bayes_risk(p_post_1, cfg.false_dispatch_cost, cfg.missed_defect_cost)
    r_term_0, _ = terminal_bayes_risk(p_post_0, cfg.false_dispatch_cost, cfg.missed_defect_cost)

    b1 = {
        "outcome": 1,
        "prob": p_y1,
        "posterior_p": p_post_1,
        "post_std_m": post_std,
        "terminal_risk": r_term_1 + p_post_1 * loc_factor,
    }
    b0 = {
        "outcome": 0,
        "prob": p_y0,
        "posterior_p": p_post_0,
        "post_std_m": post_std,
        "terminal_risk": r_term_0 + p_post_0 * loc_factor,
    }
    return b1, b0


def sequence_preposterior_risk(
    all_targets: dict[str, BeliefTarget],
    revisited_track_ids: tuple[str, ...],
    cfg: SequentialRiskConfig,
) -> dict:
    """Compute exact expected terminal total Bayes misjudgment risk over all 2^m observation branches.

    Raises ValueError if any track_id appears more than once (prevents duplicate evidence accumulation).
    """
    if len(set(revisited_track_ids)) != len(revisited_track_ids):
        raise ValueError("duplicate track_id in action sequence: cannot double-count target evidence")

    pre_risks = {tid: target_pre_revisit_risk(t, cfg) for tid, t in all_targets.items()}
    baseline_risk = sum(pre_risks.values())
    revisited_set = set(revisited_track_ids)
    unvisited_risk = sum(r for tid, r in pre_risks.items() if tid not in revisited_set)

    if not revisited_track_ids:
        return {
            "baseline_no_dispatch_risk": baseline_risk,
            "expected_terminal_bayes_risk": baseline_risk,
            "expected_total_risk_reduction": 0.0,
            "branch_count": 1,
            "branch_prob_sum": 1.0,
        }

    per_step_branches = [preposterior_branches(all_targets[tid], cfg) for tid in revisited_track_ids]
    prob_sum = 0.0
    expected_revisited_risk = 0.0
    branch_count = 0
    for combo in product(*per_step_branches):
        branch_count += 1
        leaf_prob = 1.0
        leaf_risk = 0.0
        for br in combo:
            leaf_prob *= br["prob"]
            leaf_risk += br["terminal_risk"]
        prob_sum += leaf_prob
        expected_revisited_risk += leaf_prob * leaf_risk

    if abs(prob_sum - 1.0) > 1e-9:
        raise RuntimeError(f"preposterior branch probabilities do not sum to 1: {prob_sum}")

    obs_cost_total = len(revisited_track_ids) * cfg.revisit_obs_cost
    total_expected_risk = unvisited_risk + expected_revisited_risk + obs_cost_total
    return {
        "baseline_no_dispatch_risk": baseline_risk,
        "expected_terminal_bayes_risk": total_expected_risk,
        "expected_total_risk_reduction": baseline_risk - total_expected_risk,
        "branch_count": branch_count,
        "branch_prob_sum": prob_sum,
    }


def plan_sequential_horizon(
    *,
    config: SequentialHorizonConfig,
    viewpoints: Iterable[SequentialViewpoint],
    start: XY,
    anchor: XY | None,
    route_distance: RouteDistance,
    speed: float,
    now: float,
    reserved_path: float,
    reserved_time: float,
) -> tuple[SequentialViewpoint | None, dict]:
    """Enumerate all legal revisit sequences (length 0..horizon) under hard budgets
    and return the first action of the exact globally optimal sequence (or None for no_dispatch).
    """
    t0 = time.perf_counter()
    dist_cache: dict[tuple[XY, XY], float | None] = {}

    def distance(a: XY, b: XY) -> float | None:
        key = (a, b)
        if key not in dist_cache:
            dist_cache[key] = route_distance(a, b)
        return dist_cache[key]

    baseline = distance(start, anchor) if anchor is not None else 0.0
    remaining_path = None if config.path_budget is None else max(0.0, config.path_budget - reserved_path)
    remaining_time = None if config.time_budget is None else max(0.0, config.time_budget - reserved_time)

    # Group viewpoints by track_id deterministically and cap candidate targets at config.max_targets
    by_track: dict[str, list[SequentialViewpoint]] = {}
    all_targets: dict[str, BeliefTarget] = {}
    for vp in viewpoints:
        tid = vp.target.track_id
        all_targets[tid] = vp.target
        by_track.setdefault(tid, []).append(vp)

    selected_tids = sorted(by_track.keys())[: config.max_targets]
    all_targets = {tid: all_targets[tid] for tid in selected_tids}

    # Filter viewpoints per target to reachable ones (from start, and to anchor if anchor exists)
    reachable_views: list[SequentialViewpoint] = []
    unreachable_views: list[dict] = []
    for tid in selected_tids:
        kept = 0
        for vp in sorted(by_track[tid], key=lambda v: (v.task.task_id or "", v.viewpoint_id)):
            out_d = distance(start, vp.task.xy)
            ret_d = distance(vp.task.xy, anchor) if anchor is not None and out_d is not None else (
                0.0 if anchor is None else None
            )
            if baseline is None or out_d is None or ret_d is None:
                unreachable_views.append({
                    "task_id": vp.task.task_id,
                    "track_id": tid,
                    "viewpoint_id": vp.viewpoint_id,
                    "reason": "unreachable_baseline" if baseline is None else (
                        "unreachable_outbound" if out_d is None else "unreachable_return"
                    ),
                })
                continue
            if kept < config.max_viewpoints_per_target:
                reachable_views.append(vp)
                kept += 1

    # Always include the empty no_dispatch sequence (length 0)
    no_disp = sequence_preposterior_risk(all_targets, (), config)
    best_entry = {
        "sequence": (),
        "expected_terminal_bayes_risk": no_disp["expected_terminal_bayes_risk"],
        "expected_total_risk_reduction": 0.0,
        "total_additional_path_m": 0.0,
        "total_additional_time_s": 0.0,
        "branch_count": 1,
        "branch_prob_sum": 1.0,
    }
    best_key = (
        round(best_entry["expected_terminal_bayes_risk"], 12),
        0.0,
        0,
        (),
    )

    legal_sequences_evaluated = 1  # counts no_dispatch
    infeasible_budget_pruned = 0
    infeasible_unreachable_pruned = 0
    per_step_overhead = config.observation_duration + config.rotation_duration
    max_depth = min(config.horizon, len(selected_tids))

    # DFS exact enumeration of all legal sequences of length 1..max_depth with distinct track_ids
    def dfs(
        seq: tuple[SequentialViewpoint, ...],
        used_tids: frozenset[str],
        last_xy: XY,
        cum_travel: float,
    ) -> None:
        nonlocal best_entry, best_key, legal_sequences_evaluated
        nonlocal infeasible_budget_pruned, infeasible_unreachable_pruned
        if len(seq) >= max_depth:
            return
        for vp in reachable_views:
            tid = vp.target.track_id
            if tid in used_tids:
                continue
            hop = distance(last_xy, vp.task.xy)
            if hop is None:
                infeasible_unreachable_pruned += 1
                continue
            new_travel = cum_travel + hop
            ret = distance(vp.task.xy, anchor) if anchor is not None else 0.0
            if ret is None:
                infeasible_unreachable_pruned += 1
                continue
            add_path = max(0.0, new_travel + ret - baseline)
            new_seq = seq + (vp,)
            add_time = add_path / speed + len(new_seq) * per_step_overhead

            over_path = remaining_path is not None and add_path > remaining_path + 1e-12
            over_time = remaining_time is not None and add_time > remaining_time + 1e-12
            if over_path or over_time:
                infeasible_budget_pruned += 1
                continue

            legal_sequences_evaluated += 1
            tids_tuple = tuple(v.target.track_id for v in new_seq)
            risk_eval = sequence_preposterior_risk(all_targets, tids_tuple, config)
            cand_key = (
                round(risk_eval["expected_terminal_bayes_risk"], 12),
                round(add_path, 9),
                len(new_seq),
                tuple((v.task.task_id or "", v.viewpoint_id) for v in new_seq),
            )
            if cand_key < best_key:
                best_key = cand_key
                best_entry = {
                    "sequence": new_seq,
                    "expected_terminal_bayes_risk": risk_eval["expected_terminal_bayes_risk"],
                    "expected_total_risk_reduction": risk_eval["expected_total_risk_reduction"],
                    "total_additional_path_m": add_path,
                    "total_additional_time_s": add_time,
                    "branch_count": risk_eval["branch_count"],
                    "branch_prob_sum": risk_eval["branch_prob_sum"],
                }
            # Continue extending sequence up to max_depth
            dfs(new_seq, used_tids | {tid}, vp.task.xy, new_travel)

    if baseline is not None and max_depth > 0:
        dfs((), frozenset(), start, 0.0)

    planning_time_ms = (time.perf_counter() - t0) * 1000.0
    winner: SequentialViewpoint | None = best_entry["sequence"][0] if best_entry["sequence"] else None

    # Build candidate summary rows compatible with scheduler.start_task()
    candidates = []
    selected_idx = None
    for vp in reachable_views:
        out_d = distance(start, vp.task.xy)
        ret_d = distance(vp.task.xy, anchor) if anchor is not None else 0.0
        first_add_path = max(0.0, out_d + ret_d - baseline)
        first_add_time = first_add_path / speed + per_step_overhead
        is_sel = winner is not None and vp.task.task_id == winner.task.task_id and vp.viewpoint_id == winner.viewpoint_id
        if is_sel:
            selected_idx = len(candidates)
        candidates.append({
            "task_id": vp.task.task_id,
            "track_id": vp.target.track_id,
            "viewpoint_id": vp.viewpoint_id,
            "viewpoint_pose": [vp.task.x, vp.task.y, vp.task.yaw],
            "target_position": list(vp.target.position),
            "class_id": vp.target.dominant_class,
            "existence_prob": vp.target.existence_prob,
            "position_std_m": vp.target.position_std_m,
            "outbound_path_m": out_d,
            "return_path_m": ret_d,
            "baseline_path_m": baseline,
            "additional_path_m": first_add_path,
            "additional_time_s": first_add_time,
            "over_path_budget": remaining_path is not None and first_add_path > remaining_path + 1e-12,
            "over_time_budget": remaining_time is not None and first_add_time > remaining_time + 1e-12,
            "action": "revisit" if is_sel else "not_selected",
            "reason": "selected" if is_sel else "suboptimal_in_horizon",
            "selected": is_sel,
        })

    for uv in unreachable_views:
        candidates.append({
            **uv,
            "additional_path_m": None,
            "additional_time_s": None,
            "over_path_budget": None,
            "over_time_budget": None,
            "action": "abandon_unreachable",
            "selected": False,
        })

    log = {
        "policy": "sequential_horizon",
        "horizon": config.horizon,
        "max_targets": config.max_targets,
        "time_s": now,
        "start": list(start),
        "anchor": list(anchor) if anchor is not None else None,
        "baseline_path_m": baseline,
        "reserved_path_m": reserved_path,
        "reserved_time_s": reserved_time,
        "remaining_path_budget_m": remaining_path,
        "remaining_time_budget_s": remaining_time,
        "selected_task_id": winner.task.task_id if winner else None,
        "selected_viewpoint_id": winner.viewpoint_id if winner else None,
        "selected_candidate_index": selected_idx,
        "selected_action": "revisit" if winner is not None else "no_dispatch",
        "selected_sequence": [
            {"task_id": v.task.task_id, "track_id": v.target.track_id, "viewpoint_id": v.viewpoint_id}
            for v in best_entry["sequence"]
        ],
        "baseline_no_dispatch_risk": no_disp["baseline_no_dispatch_risk"],
        "expected_terminal_bayes_risk": best_entry["expected_terminal_bayes_risk"],
        "expected_total_risk_reduction": best_entry["expected_total_risk_reduction"],
        "total_sequence_additional_path_m": best_entry["total_additional_path_m"],
        "total_sequence_additional_time_s": best_entry["total_additional_time_s"],
        "branch_count": best_entry["branch_count"],
        "branch_prob_sum": best_entry["branch_prob_sum"],
        "legal_sequences_evaluated": legal_sequences_evaluated,
        "infeasible_budget_pruned": infeasible_budget_pruned,
        "infeasible_unreachable_pruned": infeasible_unreachable_pruned,
        "planning_time_ms": planning_time_ms,
        "candidates": candidates,
    }
    return winner, log
