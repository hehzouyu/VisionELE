"""Sequential revisit decision based on expected misjudgment risk (Bayes VoI).

Path and time budgets are enforced strictly as HARD constraints.
There is NO lambda_path / lambda_time weight search.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
import math

from ..integration.schema import TaskPoint
from .sequential_belief import BeliefTarget

XY = tuple[float, float]
RouteDistance = Callable[[XY, XY], float | None]


@dataclass(frozen=True)
class SequentialRiskConfig:
    """Decision-theoretic risk parameters (hard path/time constraints, no lambda weights)."""
    # Misjudgment costs
    false_dispatch_cost: float = 1.0      # C_fp: cost of confirming/acting on a false defect
    missed_defect_cost: float = 2.0       # C_fn: cost of rejecting/missing a true defect
    localization_risk_cost: float = 0.8   # C_loc: risk of mis-inspecting due to poor 2D localization
    localization_ref_std_m: float = 0.50  # reference 2D std for normalizing localization risk
    revisit_obs_cost: float = 0.05        # fixed minimum risk-reduction threshold to justify a revisit

    # Expected close-range revisit observation model (simulation-only)
    revisit_p_detect_true: float = 0.92
    revisit_p_detect_false: float = 0.08
    revisit_loc_std_factor: float = 0.40  # expected std reduction ratio after close revisit

    # Hard feasibility budgets (NO lambda penalty weights)
    path_budget: float | None = 10.0
    time_budget: float | None = 21.0
    max_candidates: int = 4
    observation_duration: float = 0.25
    rotation_duration: float = 0.0
    speed_fraction: float = 0.65

    def __post_init__(self) -> None:
        for name in (
            "false_dispatch_cost", "missed_defect_cost", "localization_risk_cost",
            "localization_ref_std_m", "revisit_obs_cost",
            "observation_duration", "rotation_duration",
        ):
            val = getattr(self, name)
            if not math.isfinite(val) or val < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.localization_ref_std_m <= 0:
            raise ValueError("localization_ref_std_m must be positive")
        if not 0.0 < self.revisit_p_detect_false < self.revisit_p_detect_true < 1.0:
            raise ValueError("require 0 < revisit_p_detect_false < revisit_p_detect_true < 1")
        if not 0.0 < self.revisit_loc_std_factor <= 1.0:
            raise ValueError("revisit_loc_std_factor must be in (0, 1]")
        for name in ("path_budget", "time_budget"):
            val = getattr(self, name)
            if val is not None and (not math.isfinite(val) or val < 0):
                raise ValueError(f"{name} must be null or finite and nonnegative")
        if not 0.0 < self.speed_fraction <= 1.0 or type(self.max_candidates) is not int or self.max_candidates < 1:
            raise ValueError("invalid speed_fraction or max_candidates")


@dataclass(frozen=True)
class SequentialViewpoint:
    viewpoint_id: str
    task: TaskPoint
    target: BeliefTarget


def terminal_bayes_risk(p_exist: float, c_fp: float, c_fn: float) -> tuple[float, str]:
    """Return (min expected misjudgment risk without revisiting, optimal terminal action)."""
    p = min(1.0, max(0.0, float(p_exist)))
    r_confirm = c_fp * (1.0 - p)
    r_reject = c_fn * p
    if r_confirm <= r_reject:
        return r_confirm, "confirm"
    return r_reject, "reject"


def expected_revisit_risk_reduction(target: BeliefTarget, cfg: SequentialRiskConfig) -> dict:
    """Compute pre-revisit risk, expected post-revisit risk, and Value of Information (delta_risk)."""
    p = target.existence_prob
    std_m = target.position_std_m
    r_term, term_action = terminal_bayes_risk(p, cfg.false_dispatch_cost, cfg.missed_defect_cost)
    r_loc_pre = p * cfg.localization_risk_cost * min(1.0, std_m / cfg.localization_ref_std_m)
    r_pre = r_term + r_loc_pre

    # Expected posterior existence risk after one close-range revisit observation Y in {1, 0}
    pd = cfg.revisit_p_detect_true
    pf = cfg.revisit_p_detect_false
    p_y1 = p * pd + (1.0 - p) * pf
    p_y0 = 1.0 - p_y1

    p_post_1 = (p * pd) / p_y1 if p_y1 > 1e-12 else p
    p_post_0 = (p * (1.0 - pd)) / p_y0 if p_y0 > 1e-12 else p
    r_post_1, _ = terminal_bayes_risk(p_post_1, cfg.false_dispatch_cost, cfg.missed_defect_cost)
    r_post_0, _ = terminal_bayes_risk(p_post_0, cfg.false_dispatch_cost, cfg.missed_defect_cost)
    r_exist_post = p_y1 * r_post_1 + p_y0 * r_post_0

    r_loc_post = p * cfg.localization_risk_cost * min(
        1.0, (cfg.revisit_loc_std_factor * std_m) / cfg.localization_ref_std_m
    )
    r_post = r_exist_post + r_loc_post
    delta_r = max(0.0, r_pre - r_post)

    return {
        "existence_prob": p,
        "position_std_m": std_m,
        "terminal_action": term_action,
        "pre_revisit_risk": r_pre,
        "expected_post_revisit_risk": r_post,
        "expected_risk_reduction": delta_r,
    }


def rank_sequential_revisits(
    *,
    config: SequentialRiskConfig,
    viewpoints: Iterable[SequentialViewpoint],
    start: XY,
    anchor: XY | None,
    route_distance: RouteDistance,
    speed: float,
    now: float,
    reserved_path: float,
    reserved_time: float,
) -> tuple[SequentialViewpoint | None, dict]:
    """Rank feasible revisit viewpoints by expected misjudgment risk reduction under hard budgets."""
    distances: dict[tuple[XY, XY], float | None] = {}

    def distance(a: XY, b: XY) -> float | None:
        key = (a, b)
        if key not in distances:
            distances[key] = route_distance(a, b)
        return distances[key]

    baseline = distance(start, anchor) if anchor is not None else 0.0
    remaining_path = None if config.path_budget is None else max(0.0, config.path_budget - reserved_path)
    remaining_time = None if config.time_budget is None else max(0.0, config.time_budget - reserved_time)

    rows = []
    available = []
    for view in viewpoints:
        target = view.target
        out = distance(start, view.task.xy)
        back = distance(view.task.xy, anchor) if anchor is not None and out is not None else (
            0.0 if anchor is None else None
        )
        risk_info = expected_revisit_risk_reduction(target, config)
        additional = translation = seconds = None
        over_path = over_time = None
        action = "abandon_unreachable"
        reason = "unreachable_outbound" if out is None else (
            "unreachable_return" if back is None else "unreachable_baseline"
        )
        if out is not None and back is not None and baseline is not None:
            additional = max(0.0, out + back - baseline)
            translation = additional / speed
            seconds = translation + config.observation_duration + config.rotation_duration
            over_path = remaining_path is not None and additional > remaining_path
            over_time = remaining_time is not None and seconds > remaining_time
            if over_path and over_time:
                action = "abandon_budget"
                reason = "path_and_time_budget_exceeded"
            elif over_path:
                action = "abandon_budget"
                reason = "path_budget_exceeded"
            elif over_time:
                action = "abandon_budget"
                reason = "time_budget_exceeded"
            elif risk_info["expected_risk_reduction"] <= config.revisit_obs_cost:
                if risk_info["terminal_action"] == "confirm":
                    action = "confirm_no_revisit"
                    reason = "risk_reduction_below_obs_cost_confirm"
                else:
                    action = "reject"
                    reason = "risk_reduction_below_obs_cost_reject"
            else:
                action = "revisit"
                reason = "eligible"
                # Rank by highest expected misjudgment risk reduction; break ties by shorter path then ID
                available.append((
                    -risk_info["expected_risk_reduction"],
                    additional,
                    view.task.task_id or "",
                    view.viewpoint_id,
                    len(rows),
                    view,
                ))

        rows.append({
            "task_id": view.task.task_id,
            "track_id": target.track_id,
            "viewpoint_id": view.viewpoint_id,
            "viewpoint_pose": [view.task.x, view.task.y, view.task.yaw],
            "target_position": list(target.position),
            "class_id": target.dominant_class,
            "existence_prob": risk_info["existence_prob"],
            "position_std_m": risk_info["position_std_m"],
            "effective_observations": target.effective_observations,
            "mean_correlation": target.mean_correlation,
            "pre_revisit_risk": risk_info["pre_revisit_risk"],
            "expected_post_revisit_risk": risk_info["expected_post_revisit_risk"],
            "expected_risk_reduction": risk_info["expected_risk_reduction"],
            "outbound_path_m": out,
            "return_path_m": back,
            "baseline_path_m": baseline,
            "additional_path_m": additional,
            "additional_time_s": seconds,
            "over_path_budget": over_path,
            "over_time_budget": over_time,
            "action": action,
            "reason": reason,
            "selected": False,
        })

    winner = None
    selected = None
    if available:
        available.sort(key=lambda item: item[:4])
        selected, winner = available[0][4], available[0][5]
        rows[selected]["selected"] = True
        rows[selected]["reason"] = "selected"

    return winner, {
        "policy": "sequential_risk",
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
        "selected_candidate_index": selected,
        "candidates": rows,
    }
