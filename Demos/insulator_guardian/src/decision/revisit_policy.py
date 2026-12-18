"""Choose an already-confirmed revisit viewpoint using a shared route estimator."""
from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
import json
import math
from pathlib import Path

from ..integration.schema import TaskPoint
from .target_lifecycle import LifecycleConfig, Target

XY = tuple[float, float]
RouteDistance = Callable[[XY, XY], float | None]


@dataclass(frozen=True)
class UtilityConfig:
    benefit_provider: str = "raw_evidence_heuristic"
    lambda_path: float = 0.25
    lambda_time: float = 0.15
    lambda_collision: float = 0.0
    require_positive: bool = True
    path_budget: float | None = 12.0
    time_budget: float | None = 35.0
    max_candidates: int = 8
    distance_normalization: float = 5.0
    time_normalization: float = 10.0
    observation_duration: float = 0.0
    rotation_duration: float = 0.0
    speed_fraction: float = 0.65
    risk_by_class: dict[int, float] = field(default_factory=lambda: {1: 1.0, 2: 1.0})
    calibrator_path: str | None = None
    calibrator_hash: str | None = None
    frozen_split_path: str | None = None

    def __post_init__(self) -> None:
        for name in ("lambda_path", "lambda_time", "observation_duration", "rotation_duration"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        for name in ("path_budget", "time_budget"):
            value = getattr(self, name)
            if value is not None and (not math.isfinite(value) or value < 0):
                raise ValueError(f"{name} must be null or finite and nonnegative")
        for name in ("distance_normalization", "time_normalization"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.lambda_collision != 0:
            raise ValueError("lambda_collision must be zero while route collision risk is unavailable")
        if not 0 < self.speed_fraction <= 1 or type(self.max_candidates) is not int or self.max_candidates < 1:
            raise ValueError("invalid speed_fraction or max_candidates")
        if not set(self.risk_by_class) <= {1, 2} or any(
            not math.isfinite(v) or v < 0 for v in self.risk_by_class.values()
        ):
            raise ValueError("risk_by_class must map defect classes to finite nonnegative priorities")


class BenefitProvider:
    def __init__(self, config: UtilityConfig, lifecycle: LifecycleConfig):
        self.kind = config.benefit_provider
        self.lifecycle = lifecycle
        self.calibrator_hash = None
        if self.kind == "raw_evidence_heuristic":
            if lifecycle.evidence_source != "raw_confidence":
                raise ValueError("raw_evidence_heuristic requires raw_confidence evidence")
        elif self.kind == "calibrated_probability":
            if not (config.calibrator_path and config.calibrator_hash and config.frozen_split_path):
                raise ValueError("calibrated_probability requires a frozen calibrator, hash and split")
            from ..vision.confidence_calibration import canonical_hash, load_calibrator
            from ..vision.source_groups import validate_frozen_split

            split = json.loads(Path(config.frozen_split_path).read_text(encoding="utf-8"))
            if any(split["roles"][r]["status"] == "data_gap" or not split["roles"][r]["images"]
                   for r in ("calibration", "internal_validation", "final_test")):
                raise ValueError("calibrated_probability unavailable while frozen split has data_gap")
            validate_frozen_split(split)
            calibrated = load_calibrator(Path(config.calibrator_path))
            if (calibrated["calibrator_hash"] != config.calibrator_hash
                    or calibrated.get("frozen_split_hash") != canonical_hash(split)
                    or calibrated.get("grouping_version") != split["grouping_version"]):
                raise ValueError("calibrator or frozen split hash mismatch")
            if lifecycle.evidence_source != "calibrated_probability":
                raise ValueError("calibrated_probability provider requires the same lifecycle evidence source")
            self.calibrator_hash = config.calibrator_hash
        else:
            raise ValueError(f"unknown benefit provider: {self.kind}")

    def score(self, target: Target, now: float) -> float:
        evidence = sum(target.class_evidence.values())
        age = max(0.0, now - target.last_seen)
        freshness = 2 ** (-age / self.lifecycle.evidence_half_life_s) if self.lifecycle.temporal_decay else 1.0
        support = min(1.0, target.unique_frame_count / self.lifecycle.min_unique_frames)
        if self.calibrator_hash is None:
            strength = evidence / (evidence + self.lifecycle.confirm_evidence)
        else:
            # These are probabilities of detection-box correctness. Their weighted
            # mean is used as a scheduling proxy, never as existence probability.
            hits = [row for row in target.evidence_timeline if row["kind"] == "observation"
                    and now - row["time_s"] <= self.lifecycle.evidence_window_s]
            weights = [2 ** (-(now - row["time_s"]) / self.lifecycle.evidence_half_life_s) for row in hits]
            strength = evidence / sum(weights) if weights else 0.0
        return min(1.0, strength * freshness * support)


@dataclass(frozen=True)
class Viewpoint:
    viewpoint_id: str
    task: TaskPoint
    target: Target


def rank_revisits(*, policy: str, config: UtilityConfig, provider: BenefitProvider,
                  viewpoints: Iterable[Viewpoint], start: XY, anchor: XY | None,
                  route_distance: RouteDistance, speed: float, now: float,
                  reserved_path: float, reserved_time: float) -> tuple[Viewpoint | None, dict]:
    """Score viewpoints and keep every evaluated result, including rejected ones."""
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
        benefit = provider.score(target, now)
        risk = config.risk_by_class.get(target.dominant_class, 1.0)
        additional = translation = seconds = path_cost = time_cost = utility = None
        over_path = over_time = None
        reason = "unreachable_outbound" if out is None else (
            "unreachable_return" if back is None else "unreachable_baseline"
        )
        if out is not None and back is not None and baseline is not None:
            additional = max(0.0, out + back - baseline)
            translation = additional / speed
            seconds = translation + config.observation_duration + config.rotation_duration
            path_cost = additional / config.distance_normalization
            time_cost = seconds / config.time_normalization
            utility = benefit * risk - config.lambda_path * path_cost - config.lambda_time * time_cost
            over_path = remaining_path is not None and additional > remaining_path
            over_time = remaining_time is not None and seconds > remaining_time
            if over_path and over_time:
                reason = "path_and_time_budget_exceeded"
            elif over_path:
                reason = "path_budget_exceeded"
            elif over_time:
                reason = "time_budget_exceeded"
            elif policy == "utility" and config.require_positive and utility <= 0:
                reason = "nonpositive_utility"
            else:
                reason = "lower_rank"
                rank = (out,) if policy == "nearest" else (-utility,)
                available.append(((*rank, target.track_id, view.viewpoint_id), view, len(rows)))
        rows.append({
            "track_id": target.track_id, "task_id": view.task.task_id, "viewpoint_id": view.viewpoint_id,
            "viewpoint": view.task.xy, "evidence_source": target.evidence_source,
            "benefit_provider": provider.kind, "benefit_proxy": benefit, "R_risk": risk,
            "class_evidence": dict(target.class_evidence), "unique_frames": target.unique_frame_count,
            "last_seen_s": target.last_seen, "outbound_m": out, "return_m": back, "baseline_m": baseline,
            "additional_path_m": additional, "additional_translation_s": translation,
            "observation_duration_s": config.observation_duration, "rotation_duration_s": config.rotation_duration,
            "additional_time_s": seconds, "C_path": path_cost, "C_time": time_cost, "C_collision": None,
            "collision_status": "unavailable", "lambda_path": config.lambda_path,
            "lambda_time": config.lambda_time, "lambda_collision": config.lambda_collision, "U": utility,
            "over_path_budget": over_path, "over_time_budget": over_time,
            "selected": False, "eligible_rank": None, "reason": reason,
        })
    winner = None
    selected_index = None
    if available:
        available.sort(key=lambda item: item[0])
        for rank, (_, _, index) in enumerate(available, 1):
            rows[index]["eligible_rank"] = rank
        _, winner, selected_index = available[0]
        rows[selected_index].update(selected=True, reason="best_utility" if policy == "utility" else "nearest_astar")
    log = {
        "policy": policy, "robot_xy": start, "next_inspection_xy": anchor, "time_s": now,
        "remaining_path_budget_m": remaining_path, "remaining_time_budget_s": remaining_time,
        "estimated_speed_mps": speed, "distance_normalization_m": config.distance_normalization,
        "time_normalization_s": config.time_normalization, "selected_candidate_index": selected_index,
        "candidates": rows,
        "decision": "dispatch_revisit" if winner else ("continue_inspection" if anchor else "wait"),
    }
    return winner, log
