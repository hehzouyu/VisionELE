"""Deterministic map-space association and revisit bookkeeping for one stream."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
import math
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from ..integration.schema import DEFECT_CLASS_IDS, DetectionEvent
from ..utils.io import append_jsonl, read_jsonl


@dataclass(frozen=True)
class LifecycleConfig:
    association_radius_m: float = 0.55
    association_mode: str = "target"
    temporal_decay: bool = True
    association_gap_s: float = 1.5
    evidence_window_s: float = 3.0
    evidence_half_life_s: float = 2.0
    candidate_min_evidence: float = 0.15
    min_observation_confidence: float = 0.5
    evidence_source: str = "raw_confidence"
    min_unique_frames: int = 3
    confirm_evidence: float = 1.5
    compatible_class_pairs: tuple[tuple[int, int], ...] = ()
    task_dedupe_radius_m: float = 0.55
    task_timeout_s: float = 45.0
    stream_id: str = "inspection"
    task_history_path: str | None = None

    def __post_init__(self) -> None:
        for name in ("association_radius_m", "association_gap_s", "evidence_window_s",
                     "evidence_half_life_s", "confirm_evidence", "task_dedupe_radius_m", "task_timeout_s"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        if type(self.min_unique_frames) is not int or self.min_unique_frames < 2:
            raise ValueError("min_unique_frames must be an integer >= 2")
        if not 0 <= self.candidate_min_evidence < self.confirm_evidence:
            raise ValueError("candidate_min_evidence must be below confirm_evidence")
        if not 0 <= self.min_observation_confidence <= 1 or not self.stream_id:
            raise ValueError("invalid confidence threshold or stream_id")
        if self.evidence_source not in {"raw_confidence", "calibrated_probability"}:
            raise ValueError("unknown evidence source")
        if self.association_mode not in {"target", "fixed_cells"}:
            raise ValueError("unknown association mode")
        for pair in self.compatible_class_pairs:
            if len(pair) != 2 or not set(pair) <= DEFECT_CLASS_IDS:
                raise ValueError("compatible_class_pairs must contain defect class ID pairs")


@dataclass
class Target:
    track_id: str
    position: tuple[float, float]
    first_seen: float
    last_seen: float
    class_evidence: dict[int, float] = field(default_factory=dict)
    position_uncertainty: str = "unknown"
    observation_count: int = 0
    unique_frame_count: int = 0
    observation_viewpoints: list[str | tuple[float, ...]] = field(default_factory=list)
    state: str = "candidate"
    evidence_timeline: list[dict] = field(default_factory=list)
    task_id: str | None = None
    evidence_source: str = "raw_confidence"
    _hits: list[tuple[float, int, float]] = field(default_factory=list, repr=False)
    _class_totals: dict[int, float] = field(default_factory=dict, repr=False)

    @property
    def dominant_class(self) -> int:
        return min(self._class_totals, key=lambda cls: (-self._class_totals[cls], cls))

    def summary(self) -> dict:
        return {key: value for key, value in vars(self).items() if not key.startswith("_")}


class TargetLifecycle:
    """Consume ordered frame events. Input positions must already be in map coordinates."""

    def __init__(self, config: LifecycleConfig, stream_id: str | None = None):
        self.cfg = config
        self.stream_id = stream_id or config.stream_id
        self.tracks: dict[str, Target] = {}
        self.log: list[dict] = []
        self._frames: set[int] = set()
        self._event_ids: set[str] = set()
        self.time: float | None = None
        self.time_base: str | None = None
        self._event_id: str | None = None
        self._thresholds = {
            key: value for key, value in asdict(config).items()
            if key not in {"task_history_path", "stream_id"}
        }
        self._history: Path | None = Path(config.task_history_path) if config.task_history_path else None
        self.tasks: dict[str, dict] = {}
        if self._history is not None:
            for row in read_jsonl(self._history):
                if row["stream_id"] == self.stream_id:
                    self.tasks[row["task_id"]] = row

    def _record(self, kind: str, reason: str, track: Target | None = None,
                observation_id: str | None = None, new_state: str | None = None, **details) -> None:
        row = {
            "kind": kind, "reason": reason, "stream_id": self.stream_id,
            "time_s": self.time, "time_base": self.time_base, "event_id": self._event_id,
            "observation_id": observation_id or self._event_id,
            "track_id": track.track_id if track else None,
            "old_state": track.state if track else None,
            "new_state": new_state or (track.state if track else None),
            "evidence": dict(track.class_evidence) if track else {},
            "evidence_source": track.evidence_source if track else self.cfg.evidence_source,
            "thresholds": self._thresholds,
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

    def _refresh_evidence(self, track: Target, now: float) -> None:
        if self.cfg.temporal_decay:
            track._hits = [hit for hit in track._hits if now - hit[0] <= self.cfg.evidence_window_s]
        evidence: dict[int, float] = {}
        for time, cls, confidence in track._hits:
            weight = 2 ** (-(now - time) / self.cfg.evidence_half_life_s) if self.cfg.temporal_decay else 1
            evidence[cls] = evidence.get(cls, 0.0) + confidence * weight
        track.class_evidence = evidence

    def _clock(self, event: DetectionEvent) -> tuple[float, str]:
        if event.timestamp_s is not None and math.isfinite(event.timestamp_s):
            return event.timestamp_s, "stream_seconds"
        if event.timestamp_s is None and event.timestamp is not None:
            try:
                timestamp = datetime.fromisoformat(event.timestamp)
                if timestamp.tzinfo is not None:
                    return timestamp.timestamp(), "utc_seconds"
            except (ValueError, OverflowError, OSError):
                pass
        raise ValueError("missing or invalid observation timestamp")

    def update(self, event: DetectionEvent, viewpoint: str | tuple[float, ...] | None = None
               ) -> list[Target]:
        """Return confirmed tracks seen in this frame after one-to-one assignment."""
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
            reason = "time_base_changed" if time_base != self.time_base else "time_regression"
            self._record("frame_ignored", reason, frame_id=event.frame_id, input_time_s=now)
            return []
        self.time, self.time_base = now, time_base
        self._frames.add(event.frame_id)
        self._event_ids.add(event.event_id)

        active = []
        for track in self.tracks.values():
            if track.state == "decayed":
                continue
            gap = now - track.last_seen
            self._refresh_evidence(track, now)
            if track.state == "candidate" and self.cfg.temporal_decay:
                reason = None
                if gap > self.cfg.evidence_window_s:
                    reason = "observation_window_elapsed"
                elif not track._hits or sum(track.class_evidence.values()) < self.cfg.candidate_min_evidence:
                    reason = "evidence_decayed"
                if reason:
                    self._record("transition", reason, track, new_state="decayed")
                    track._hits.clear()
                    track.class_evidence.clear()
                    continue
            if not self.cfg.temporal_decay or gap <= self.cfg.association_gap_s:
                active.append(track)

        observations = {}
        edges = []
        for index, det in enumerate(event.detections):
            if not det.is_defect:
                continue
            observation_id = f"{event.event_id}:{index}"
            score = getattr(det, self.cfg.evidence_source)
            if score is None:
                self._record("observation_rejected", "missing_calibrated_probability",
                             observation_id=observation_id, class_id=det.class_id)
                continue
            if score < self.cfg.min_observation_confidence:
                continue
            if det.world_xy is None or not all(map(math.isfinite, det.world_xy)):
                self._record("observation_rejected", "missing_or_invalid_map_position",
                             observation_id=observation_id, class_id=det.class_id)
                continue
            observations[index] = (det, score)
            for track in active:
                if self.cfg.association_mode == "fixed_cells":
                    size = self.cfg.association_radius_m
                    occupied = tuple(math.floor(x / size) for x in track.position)
                    observed = tuple(math.floor(x / size) for x in det.world_xy)
                    if occupied == observed:
                        edges.append((0.0, track.track_id, index))
                elif self._compatible(track.dominant_class, det.class_id):
                    distance = math.dist(track.position, det.world_xy)
                    if distance <= self.cfg.association_radius_m:
                        edges.append((distance, track.track_id, index))

        matched: dict[int, str] = {}
        taken: set[str] = set()
        for _, track_id, index in sorted(edges):
            if index not in matched and track_id not in taken:
                matched[index] = track_id
                taken.add(track_id)

        confirmed = []
        for index, (det, score) in observations.items():
            track_id = matched.get(index)
            observation_id = f"{event.event_id}:{index}"
            if track_id is None:
                key = f"visionele:{self.stream_id}:{event.frame_id}:{index}"
                track_id = f"track-{uuid5(NAMESPACE_URL, key).hex}"
                track = Target(track_id, det.world_xy, now, now, evidence_source=self.cfg.evidence_source)
                self.tracks[track_id] = track
                self._record("transition", "new_candidate", track, observation_id,
                             new_state="candidate", old_state=None)
            else:
                track = self.tracks[track_id]

            track.observation_count += 1
            track.unique_frame_count += 1
            track.last_seen = now
            count = track.observation_count
            track.position = tuple(a + (b - a) / count for a, b in zip(track.position, det.world_xy))
            if viewpoint is not None and viewpoint not in track.observation_viewpoints:
                track.observation_viewpoints.append(viewpoint)
            track._class_totals[det.class_id] = track._class_totals.get(det.class_id, 0) + score
            track._hits.append((now, det.class_id, score))
            self._refresh_evidence(track, now)
            self._record("observation", "associated" if index in matched else "first_observation",
                         track, observation_id, frame_id=event.frame_id, class_id=det.class_id,
                         confidence=score, raw_confidence=det.raw_confidence,
                         calibration_id=(det.calibration_id if self.cfg.evidence_source
                                         == "calibrated_probability" else None),
                         position=det.world_xy, viewpoint=viewpoint)
            if (track.state == "candidate" and len(track._hits) >= self.cfg.min_unique_frames
                    and sum(track.class_evidence.values()) >= self.cfg.confirm_evidence):
                self._record("transition", "cross_frame_evidence", track, observation_id,
                             new_state="confirmed", window_frame_count=len(track._hits),
                             position=track.position, class_id=track.dominant_class)
            if track.state == "confirmed":
                confirmed.append(track)
        return confirmed

    def legacy_confirmation(self, event: DetectionEvent, index: int, position, detection) -> Target:
        """Journal a confirmation supplied by the existing spatial K-counter."""
        self.time, self.time_base = self._clock(event)
        self._event_id = event.event_id
        key = f"visionele:{self.stream_id}:legacy:{event.frame_id}:{index}"
        track_id = f"track-{uuid5(NAMESPACE_URL, key).hex}"
        track = Target(track_id, position, self.time, self.time,
                       class_evidence={detection.class_id: detection.confidence},
                       observation_count=1, unique_frame_count=1)
        track._class_totals[detection.class_id] = detection.confidence
        self.tracks[track_id] = track
        self._record("transition", "legacy_spatial_confirmation", track,
                     f"{event.event_id}:{index}", new_state="confirmed", old_state=None,
                     position=position, class_id=detection.class_id)
        return track

    def task_key(self, track: Target) -> str | None:
        """Return an unused stable task key, or link this track to a prior task."""
        if track.task_id is not None:
            return None
        task_id = f"revisit-{track.track_id}"
        if task_id not in self.tasks:
            nearby = []
            for key, row in self.tasks.items():
                original = self.tracks.get(row["track_id"])
                last_seen = original.last_seen if original else row["created_s"]
                distance = math.dist(track.position, original.position if original else row["position"])
                if (track.first_seen > last_seen and distance <= self.cfg.task_dedupe_radius_m
                        and self._compatible(track.dominant_class, row["class_id"])):
                    nearby.append((distance, key))
            if not nearby:
                return task_id
            _, task_id = min(nearby)
        track.task_id = task_id
        self._record("task_suppressed", "existing_task_key", track, task_id=task_id)
        return None

    def register_task(self, track: Target, task_id: str) -> None:
        row = {
            "stream_id": self.stream_id, "task_id": task_id, "track_id": track.track_id,
            "state": "created", "created_s": self.time, "position": track.position,
            "class_id": track.dominant_class, "time_s": self.time, "time_base": self.time_base,
            "event_id": self._event_id, "reason": "confirmed_target",
        }
        self._save_task(row)
        track.task_id = task_id
        self._record("task_created", "confirmed_target", track, task_id=task_id,
                     position=track.position, class_id=track.dominant_class)

    def _save_task(self, row: dict) -> None:
        if self._history is not None:
            append_jsonl(row, self._history)
        self.tasks[row["task_id"]] = row

    def task_transition(self, task_id: str, state: str, reason: str) -> bool:
        row = self.tasks[task_id]
        allowed = {"created": {"started", "completed", "cancelled", "timed_out"},
                   "started": {"completed", "cancelled", "timed_out"}}
        if state not in allowed.get(row["state"], ()):
            return False
        self._save_task(dict(row, state=state, reason=reason, time_s=self.time,
                             time_base=self.time_base, event_id=self._event_id))
        track = self.tracks[row["track_id"]]
        self._record(f"task_{state}", reason, track, task_id=task_id,
                     old_task_state=row["state"], new_task_state=state)
        if state == "completed":
            self._record("transition", "revisit_completed", track, new_state="reinspected",
                         task_id=task_id)
        return True
