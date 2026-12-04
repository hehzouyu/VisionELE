"""Target-level sequential belief tracking with correlated-observation discounting
and 2D Gaussian/Mahalanobis uncertainty-aware association.

IMPORTANT SCOPE NOTE:
All observation likelihood parameters in this module are SIMULATION-ONLY models.
Raw detector confidence is NEVER interpreted directly as a calibrated defect
probability. Any use of this module must be paired with parameter-mismatch
stress tests and must not claim real-world probability calibration.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
import math
from pathlib import Path
from typing import Callable
from uuid import NAMESPACE_URL, uuid5

from ..integration.schema import DEFECT_CLASS_IDS, DetectionEvent
from ..utils.io import append_jsonl, read_jsonl

Cov2x2 = tuple[tuple[float, float], tuple[float, float]]


def _logit(p: float) -> float:
    p = min(1.0 - 1e-9, max(1e-9, float(p)))
    return math.log(p / (1.0 - p))


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


def _inv_2x2(m: Cov2x2) -> Cov2x2:
    a, b = m[0]
    c, d = m[1]
    det = a * d - b * c
    if not math.isfinite(det) or det <= 1e-12:
        raise ValueError("2x2 covariance matrix is singular or non-positive-definite")
    inv_det = 1.0 / det
    return ((d * inv_det, -b * inv_det), (-c * inv_det, a * inv_det))


def _mahalanobis_2d(dx: float, dy: float, cov: Cov2x2) -> float:
    inv = _inv_2x2(cov)
    q = dx * (inv[0][0] * dx + inv[0][1] * dy) + dy * (inv[1][0] * dx + inv[1][1] * dy)
    return math.sqrt(max(0.0, q))


def _kalman_update_2d(
    mean: tuple[float, float],
    cov: Cov2x2,
    obs: tuple[float, float],
    obs_cov: Cov2x2,
) -> tuple[tuple[float, float], Cov2x2]:
    s00 = cov[0][0] + obs_cov[0][0]
    s01 = cov[0][1] + obs_cov[0][1]
    s10 = cov[1][0] + obs_cov[1][0]
    s11 = cov[1][1] + obs_cov[1][1]
    s_inv = _inv_2x2(((s00, s01), (s10, s11)))
    # K = cov @ s_inv
    k00 = cov[0][0] * s_inv[0][0] + cov[0][1] * s_inv[1][0]
    k01 = cov[0][0] * s_inv[0][1] + cov[0][1] * s_inv[1][1]
    k10 = cov[1][0] * s_inv[0][0] + cov[1][1] * s_inv[1][0]
    k11 = cov[1][0] * s_inv[0][1] + cov[1][1] * s_inv[1][1]
    rx = obs[0] - mean[0]
    ry = obs[1] - mean[1]
    new_mean = (mean[0] + k00 * rx + k01 * ry, mean[1] + k10 * rx + k11 * ry)
    # new_cov = (I - K) @ cov, symmetrized for numerical stability
    ik00, ik01 = 1.0 - k00, -k01
    ik10, ik11 = -k10, 1.0 - k11
    c00 = ik00 * cov[0][0] + ik01 * cov[1][0]
    c01 = ik00 * cov[0][1] + ik01 * cov[1][1]
    c10 = ik10 * cov[0][0] + ik11 * cov[1][0]
    c11 = ik10 * cov[0][1] + ik11 * cov[1][1]
    sym_off = 0.5 * (c01 + c10)
    new_cov: Cov2x2 = ((max(1e-6, c00), sym_off), (sym_off, max(1e-6, c11)))
    return new_mean, new_cov


@dataclass(frozen=True)
class SequentialBeliefConfig:
    """Simulation-only observation & belief update parameters."""
    # Association gates
    association_radius_m: float = 1.25
    mahalanobis_gate: float = 3.035  # sqrt(chi2(df=2, p=0.99))
    association_gap_s: float = 3.0
    compatible_class_pairs: tuple[tuple[int, int], ...] = ()

    # Existence belief (simulation observation model; NOT calibrated probabilities)
    prior_exist_prob: float = 0.25
    sim_p_detect_true: float = 0.77
    sim_p_detect_false: float = 0.25
    sim_score_true_mean: float = 0.78
    sim_score_false_mean: float = 0.62
    sim_score_std: float = 0.20
    max_pos_llr: float = 2.0
    min_pos_llr: float = -0.5
    max_log_odds: float = 5.0
    min_log_odds: float = -5.0
    min_observation_confidence: float = 0.5

    # Position 2D Gaussian uncertainty model
    obs_position_sigma_m: float = 0.25
    process_noise_var_per_s: float = 0.005

    # Correlated observation discounting
    corr_time_scale_s: float = 2.25
    corr_view_distance_m: float = 1.5
    corr_view_angle_rad: float = 0.5
    corr_spatial_overlap_m: float = 0.25
    corr_discount_strength: float = 0.85
    min_effective_weight: float = 0.12

    # Negative observation (non-detection) update
    enable_negative_updates: bool = True
    negative_update_weight: float = 0.65

    # State transition thresholds
    confirm_prob_threshold: float = 0.60
    reject_prob_threshold: float = 0.15
    min_effective_observations: float = 1.45
    evidence_window_s: float = 6.0

    # Task bookkeeping
    task_dedupe_radius_m: float = 0.75
    task_timeout_s: float = 20.0
    stream_id: str = "inspection"
    task_history_path: str | None = None

    def __post_init__(self) -> None:
        for name in (
            "association_radius_m", "mahalanobis_gate", "association_gap_s",
            "sim_score_std", "obs_position_sigma_m", "corr_time_scale_s",
            "corr_view_distance_m", "corr_view_angle_rad", "corr_spatial_overlap_m",
            "evidence_window_s", "task_dedupe_radius_m", "task_timeout_s",
            "min_effective_observations",
        ):
            val = getattr(self, name)
            if not math.isfinite(val) or val <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not 0.0 < self.prior_exist_prob < 1.0:
            raise ValueError("prior_exist_prob must be in (0, 1)")
        if not 0.0 < self.sim_p_detect_true < 1.0 or not 0.0 < self.sim_p_detect_false < 1.0:
            raise ValueError("simulation detection probabilities must be in (0, 1)")
        if not 0.0 <= self.corr_discount_strength <= 1.0:
            raise ValueError("corr_discount_strength must be in [0, 1]")
        if not 0.0 < self.min_effective_weight <= 1.0:
            raise ValueError("min_effective_weight must be in (0, 1]")
        if not 0.0 < self.reject_prob_threshold < self.confirm_prob_threshold < 1.0:
            raise ValueError("require 0 < reject_prob_threshold < confirm_prob_threshold < 1")
        for pair in self.compatible_class_pairs:
            if len(pair) != 2 or not set(pair) <= DEFECT_CLASS_IDS:
                raise ValueError("compatible_class_pairs must contain defect class ID pairs")


@dataclass
class BeliefTarget:
    """Target-level sequential belief state."""
    track_id: str
    position: tuple[float, float]
    covariance: Cov2x2
    first_seen: float
    last_seen: float
    existence_log_odds: float
    class_evidence: dict[int, float] = field(default_factory=dict)
    observation_count: int = 0
    unique_frame_count: int = 0
    effective_observations: float = 0.0
    mean_correlation: float = 0.0
    last_correlation: float = 0.0
    observation_viewpoints: list[str | tuple[float, ...]] = field(default_factory=list)
    raw_observations: list[dict] = field(default_factory=list)
    state: str = "candidate"  # candidate | confirmed | rejected | decayed | reinspected
    evidence_timeline: list[dict] = field(default_factory=list)
    task_id: str | None = None
    evidence_source: str = "sim_belief_model"
    _class_totals: dict[int, float] = field(default_factory=dict, repr=False)
    _corr_sum: float = field(default=0.0, repr=False)

    @property
    def existence_prob(self) -> float:
        return _sigmoid(self.existence_log_odds)

    @property
    def position_std_m(self) -> float:
        return math.sqrt(max(0.0, self.covariance[0][0] + self.covariance[1][1]))

    @property
    def dominant_class(self) -> int:
        return min(self._class_totals, key=lambda cls: (-self._class_totals[cls], cls))

    def summary(self) -> dict:
        return {
            "track_id": self.track_id,
            "position": list(self.position),
            "covariance": [list(self.covariance[0]), list(self.covariance[1])],
            "position_std_m": self.position_std_m,
            "first_seen": self.first_seen,
            "last_seen": self.last_seen,
            "existence_log_odds": self.existence_log_odds,
            "existence_prob": self.existence_prob,
            "observation_count": self.observation_count,
            "unique_frame_count": self.unique_frame_count,
            "effective_observations": self.effective_observations,
            "mean_correlation": self.mean_correlation,
            "last_correlation": self.last_correlation,
            "state": self.state,
            "task_id": self.task_id,
            "dominant_class": self.dominant_class if self._class_totals else None,
        }


class SequentialBeliefLifecycle:
    """Drop-in experimental lifecycle maintaining per-target belief, 2x2 position
    covariance, correlated-observation discounting, and Mahalanobis association."""

    def __init__(self, config: SequentialBeliefConfig, stream_id: str | None = None):
        self.cfg = config
        self.stream_id = stream_id or config.stream_id
        self.tracks: dict[str, BeliefTarget] = {}
        self.log: list[dict] = []
        self._frames: set[int] = set()
        self._event_ids: set[str] = set()
        self.time: float | None = None
        self.time_base: str | None = None
        self._event_id: str | None = None
        self._thresholds = {
            k: v for k, v in asdict(config).items()
            if k not in {"task_history_path", "stream_id"}
        }
        self._history: Path | None = Path(config.task_history_path) if config.task_history_path else None
        self.tasks: dict[str, dict] = {}
        if self._history is not None:
            for row in read_jsonl(self._history):
                if row["stream_id"] == self.stream_id:
                    self.tasks[row["task_id"]] = row

    def _record(
        self,
        kind: str,
        reason: str,
        track: BeliefTarget | None = None,
        observation_id: str | None = None,
        new_state: str | None = None,
        **details,
    ) -> None:
        row = {
            "kind": kind,
            "reason": reason,
            "stream_id": self.stream_id,
            "time_s": self.time,
            "time_base": self.time_base,
            "event_id": self._event_id,
            "observation_id": observation_id or self._event_id,
            "track_id": track.track_id if track else None,
            "old_state": track.state if track else None,
            "new_state": new_state or (track.state if track else None),
            "existence_prob": track.existence_prob if track else None,
            "existence_log_odds": track.existence_log_odds if track else None,
            "position_std_m": track.position_std_m if track else None,
            "effective_observations": track.effective_observations if track else None,
            "evidence": dict(track.class_evidence) if track else {},
            "evidence_source": self.cfg.stream_id and "sim_belief_model",
            **details,
        }
        self.log.append(row)
        if track is not None:
            track.evidence_timeline.append(row)
            if new_state is not None:
                track.state = new_state

    def _compatible(self, left: int, right: int) -> bool:
        return left == right or any(
            {left, right} == set(pair) for pair in self.cfg.compatible_class_pairs
        )

    def _clock(self, event: DetectionEvent) -> tuple[float, str]:
        if event.timestamp_s is not None and math.isfinite(event.timestamp_s):
            return event.timestamp_s, "stream_seconds"
        if event.timestamp_s is None and event.timestamp is not None:
            try:
                ts = datetime.fromisoformat(event.timestamp)
                if ts.tzinfo is not None:
                    return ts.timestamp(), "utc_seconds"
            except (ValueError, OverflowError, OSError):
                pass
        raise ValueError("missing or invalid observation timestamp")

    def _positive_llr(self, raw_score: float) -> float:
        """Simulation-only LLR from raw detector score; raw score is NOT treated as P(defect)."""
        s = min(0.999, max(0.001, float(raw_score)))
        det_llr = math.log(self.cfg.sim_p_detect_true / self.cfg.sim_p_detect_false)
        var = self.cfg.sim_score_std ** 2
        score_llr = (
            ((s - self.cfg.sim_score_false_mean) ** 2 - (s - self.cfg.sim_score_true_mean) ** 2)
            / (2.0 * var)
        )
        return max(self.cfg.min_pos_llr, min(self.cfg.max_pos_llr, det_llr + score_llr))

    def _negative_llr(self) -> float:
        """Simulation-only LLR for a non-detection of an expected observable target."""
        return math.log((1.0 - self.cfg.sim_p_detect_true) / (1.0 - self.cfg.sim_p_detect_false))

    def _correlation_and_weight(
        self,
        track: BeliefTarget,
        now: float,
        obs_xy: tuple[float, float],
        viewpoint: str | tuple[float, ...] | None,
    ) -> tuple[float, float, dict]:
        """Compute explicit correlation discount from temporal gap, viewpoint similarity, and spatial overlap."""
        if not track.raw_observations:
            return 0.0, 1.0, {"rho_time": 0.0, "rho_view": 0.0, "rho_spatial": 0.0}
        prev = track.raw_observations[-1]
        dt = max(0.0, now - float(prev["time_s"]))
        rho_time = math.exp(-dt / self.cfg.corr_time_scale_s)

        prev_vp = prev.get("viewpoint")
        if viewpoint is None or prev_vp is None:
            rho_view = 1.0
        elif isinstance(viewpoint, str) or isinstance(prev_vp, str):
            rho_view = 1.0 if viewpoint == prev_vp else 0.0
        else:
            d_cam = math.hypot(float(viewpoint[0]) - float(prev_vp[0]), float(viewpoint[1]) - float(prev_vp[1]))
            d_yaw = abs(float(viewpoint[2]) - float(prev_vp[2])) if len(viewpoint) >= 3 and len(prev_vp) >= 3 else 0.0
            d_yaw = min(d_yaw, abs(2.0 * math.pi - d_yaw))
            rho_view = math.exp(-(d_cam / self.cfg.corr_view_distance_m + d_yaw / self.cfg.corr_view_angle_rad))

        prev_xy = prev["position"]
        d_spatial = math.hypot(obs_xy[0] - prev_xy[0], obs_xy[1] - prev_xy[1])
        rho_spatial = math.exp(-(d_spatial ** 2) / (2.0 * (self.cfg.corr_spatial_overlap_m ** 2)))

        # Repeated adjacent-frame observation with same viewpoint or high spatial overlap is discounted.
        rho = rho_time * (0.5 * rho_view + 0.5 * rho_spatial)
        w_eff = max(self.cfg.min_effective_weight, 1.0 - self.cfg.corr_discount_strength * rho)
        return rho, w_eff, {"rho_time": rho_time, "rho_view": rho_view, "rho_spatial": rho_spatial}

    def _propagate_covariance(self, track: BeliefTarget, now: float) -> Cov2x2:
        dt = max(0.0, now - track.last_seen)
        q = self.cfg.process_noise_var_per_s * dt
        c = track.covariance
        return ((c[0][0] + q, c[0][1]), (c[1][0], c[1][1] + q))

    def update(
        self,
        event: DetectionEvent,
        viewpoint: str | tuple[float, ...] | None = None,
        is_in_fov: Callable[[float, float], bool] | None = None,
    ) -> list[BeliefTarget]:
        """Consume one frame event, updating positive and negative target beliefs."""
        self._event_id = event.event_id
        if event.event_id in self._event_ids or event.frame_id in self._frames:
            self._record("frame_ignored", "duplicate_frame", frame_id=event.frame_id)
            return []
        try:
            now, time_base = self._clock(event)
        except ValueError:
            self._record("frame_ignored", "missing_or_invalid_time", frame_id=event.frame_id)
            return []
        if self.time is not None and (time_base != self.time_base or now < self.time):
            self._record("frame_ignored", "out_of_order_time", frame_id=event.frame_id)
            return []
        self._event_ids.add(event.event_id)
        self._frames.add(event.frame_id)
        self.time, self.time_base = now, time_base

        # Decay stale candidate tracks that have timed out of the observation window.
        for track in self.tracks.values():
            if track.state == "candidate" and now - track.last_seen > self.cfg.evidence_window_s:
                self._record("transition", "evidence_window_elapsed", track, new_state="decayed")

        # Filter defect observations
        obs_list = []
        for idx, det in enumerate(event.detections):
            obs_id = f"{event.event_id}:{idx}"
            if not det.is_defect:
                continue
            if det.world_xy is None or not all(math.isfinite(v) for v in det.world_xy):
                self._record("observation_rejected", "missing_map_position", observation_id=obs_id, class_id=det.class_id)
                continue
            if not math.isfinite(det.confidence) or det.confidence < self.cfg.min_observation_confidence:
                self._record("observation_rejected", "below_min_confidence", observation_id=obs_id, class_id=det.class_id)
                continue
            obs_list.append((obs_id, det.class_id, float(det.confidence), (float(det.world_xy[0]), float(det.world_xy[1]))))

        # Uncertainty-aware Mahalanobis + spatial + temporal + class association
        obs_var = self.cfg.obs_position_sigma_m ** 2
        obs_cov: Cov2x2 = ((obs_var, 0.0), (0.0, obs_var))
        pairs = []
        for oi, (_, cls, _, xy) in enumerate(obs_list):
            for tid, track in self.tracks.items():
                if track.state in {"decayed", "rejected"}:
                    continue
                if not self._compatible(cls, track.dominant_class):
                    continue
                if now - track.last_seen > self.cfg.association_gap_s:
                    continue
                euclid = math.dist(xy, track.position)
                if euclid > self.cfg.association_radius_m:
                    continue
                pred_cov = self._propagate_covariance(track, now)
                innov_cov: Cov2x2 = (
                    (pred_cov[0][0] + obs_cov[0][0], pred_cov[0][1] + obs_cov[0][1]),
                    (pred_cov[1][0] + obs_cov[1][0], pred_cov[1][1] + obs_cov[1][1]),
                )
                d_m = _mahalanobis_2d(xy[0] - track.position[0], xy[1] - track.position[1], innov_cov)
                if d_m <= self.cfg.mahalanobis_gate:
                    pairs.append((d_m, euclid, tid, oi))

        matched: dict[int, tuple[str, float, float]] = {}
        used_tracks: set[str] = set()
        for d_m, euclid, tid, oi in sorted(pairs):
            if oi not in matched and tid not in used_tracks:
                matched[oi] = (tid, d_m, euclid)
                used_tracks.add(tid)

        confirmed_now: list[BeliefTarget] = []
        for oi, (obs_id, cls, raw_conf, xy) in enumerate(obs_list):
            if oi in matched:
                tid, d_m, euclid = matched[oi]
                track = self.tracks[tid]
                rho, w_eff, corr_parts = self._correlation_and_weight(track, now, xy, viewpoint)
                pred_cov = self._propagate_covariance(track, now)
                # Inflate observation covariance inversely by effective weight to avoid overconfident collapse
                eff_var = obs_var / w_eff
                eff_cov: Cov2x2 = ((eff_var, 0.0), (0.0, eff_var))
                new_pos, new_cov = _kalman_update_2d(track.position, pred_cov, xy, eff_cov)
                track.position = new_pos
                track.covariance = new_cov
                reason = "associated_mahalanobis"
            else:
                tid = f"trk-{uuid5(NAMESPACE_URL, f'{self.stream_id}:{obs_id}').hex[:12]}"
                rho, w_eff, corr_parts = 0.0, 1.0, {"rho_time": 0.0, "rho_view": 0.0, "rho_spatial": 0.0}
                d_m, euclid = 0.0, 0.0
                track = BeliefTarget(
                    track_id=tid,
                    position=xy,
                    covariance=obs_cov,
                    first_seen=now,
                    last_seen=now,
                    existence_log_odds=_logit(self.cfg.prior_exist_prob),
                )
                self.tracks[tid] = track
                used_tracks.add(tid)
                reason = "new_track"

            raw_llr = self._positive_llr(raw_conf)
            delta_l = w_eff * raw_llr
            track.existence_log_odds = max(
                self.cfg.min_log_odds,
                min(self.cfg.max_log_odds, track.existence_log_odds + delta_l),
            )
            track.last_seen = now
            track.observation_count += 1
            track.unique_frame_count += 1
            track.effective_observations += w_eff
            track._corr_sum += rho
            track.last_correlation = rho
            track.mean_correlation = track._corr_sum / track.observation_count
            track._class_totals[cls] = track._class_totals.get(cls, 0.0) + w_eff * raw_conf
            track.class_evidence = dict(track._class_totals)
            if viewpoint is not None:
                track.observation_viewpoints.append(viewpoint)

            raw_rec = {
                "observation_id": obs_id,
                "frame_id": event.frame_id,
                "time_s": now,
                "class_id": cls,
                "raw_confidence": raw_conf,
                "position": xy,
                "viewpoint": viewpoint,
                "mahalanobis_d": d_m,
                "euclid_m": euclid,
                "correlation": rho,
                "w_eff": w_eff,
                "raw_llr": raw_llr,
                "delta_log_odds": delta_l,
                **corr_parts,
            }
            track.raw_observations.append(raw_rec)
            self._record(
                "observation",
                reason,
                track,
                observation_id=obs_id,
                class_id=cls,
                raw_confidence=raw_conf,
                position=list(track.position),
                mahalanobis_d=d_m,
                correlation=rho,
                w_eff=w_eff,
                delta_log_odds=delta_l,
            )

            if (
                track.state == "candidate"
                and track.existence_prob >= self.cfg.confirm_prob_threshold
                and track.effective_observations >= self.cfg.min_effective_observations
            ):
                self._record(
                    "transition",
                    "belief_confirmed",
                    track,
                    new_state="confirmed",
                    class_id=track.dominant_class,
                    position=list(track.position),
                )
            if track.state == "confirmed":
                confirmed_now.append(track)

        # Negative observations: tracks that were NOT detected in this frame (when observable / in FOV)
        if self.cfg.enable_negative_updates:
            neg_llr = self._negative_llr()
            for tid, track in self.tracks.items():
                if tid in used_tracks or track.state in {"decayed", "rejected", "reinspected"}:
                    continue
                if is_in_fov is not None and not is_in_fov(track.position[0], track.position[1]):
                    continue
                # Discount negative update slightly as well when frames are closely spaced
                dt = max(0.0, now - track.last_seen)
                neg_w = self.cfg.negative_update_weight * (1.0 - 0.5 * math.exp(-dt / self.cfg.corr_time_scale_s))
                delta_neg = neg_w * neg_llr
                track.existence_log_odds = max(
                    self.cfg.min_log_odds,
                    min(self.cfg.max_log_odds, track.existence_log_odds + delta_neg),
                )
                self._record(
                    "negative_observation",
                    "not_detected_in_fov",
                    track,
                    class_id=track.dominant_class,
                    position=list(track.position),
                    delta_log_odds=delta_neg,
                )
                if track.existence_prob <= self.cfg.reject_prob_threshold:
                    self._record(
                        "transition",
                        "belief_rejected",
                        track,
                        new_state="rejected",
                        class_id=track.dominant_class,
                        position=list(track.position),
                    )

        return confirmed_now

    def task_key(self, track: BeliefTarget) -> str | None:
        if track.state != "confirmed" or track.task_id is not None:
            return None
        for row in self.tasks.values():
            if (
                row["state"] in {"created", "started", "completed"}
                and self._compatible(row["class_id"], track.dominant_class)
                and math.dist(row["position"], track.position) <= self.cfg.task_dedupe_radius_m
            ):
                self._record("task_suppressed", "duplicate_task_key", track, existing_task_id=row["task_id"])
                return None
        return f"tsk-{uuid5(NAMESPACE_URL, f'{self.stream_id}:{track.track_id}').hex[:12]}"

    def register_task(self, track: BeliefTarget, task_id: str) -> dict:
        row = {
            "stream_id": self.stream_id,
            "task_id": task_id,
            "track_id": track.track_id,
            "class_id": track.dominant_class,
            "position": list(track.position),
            "state": "created",
            "created_s": self.time,
            "updated_s": self.time,
        }
        track.task_id = task_id
        self.tasks[task_id] = row
        if self._history is not None:
            append_jsonl(self._history, row)
        self._record(
            "task_created",
            "confirmed_track",
            track,
            task_id=task_id,
            class_id=track.dominant_class,
            position=list(track.position),
        )
        return row

    def task_transition(self, task_id: str, new_state: str, reason: str) -> bool:
        row = self.tasks.get(task_id)
        if row is None:
            return False
        allowed = {
            "created": {"started", "cancelled", "timed_out"},
            "started": {"completed", "cancelled", "timed_out"},
        }
        if new_state not in allowed.get(row["state"], set()):
            return False
        old_state = row["state"]
        row["state"] = new_state
        row["updated_s"] = self.time
        if self._history is not None:
            append_jsonl(self._history, dict(row))
        track = self.tracks.get(row["track_id"])
        self._record(
            f"task_{new_state}",
            reason,
            track,
            task_id=task_id,
            class_id=row["class_id"],
            position=list(row["position"]),
            old_task_state=old_state,
            new_task_state=new_state,
        )
        if new_state == "completed" and track is not None:
            self._record(
                "transition",
                "revisit_completed",
                track,
                new_state="reinspected",
                class_id=track.dominant_class,
                position=list(track.position),
            )
        return True
