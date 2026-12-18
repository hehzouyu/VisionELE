"""Versioned, detector-independent JSON observations for offline replay."""
from __future__ import annotations

import hashlib
import json
import math
import os
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from .schema import DetectionEvent

SOURCES = {"real_image", "real_video", "simulation"}


def observation_id(source: str, dataset: str, media_id: str, frame_id: int) -> str:
    identity = json.dumps([source, dataset, media_id, frame_id], ensure_ascii=False)
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class CachedFrame:
    media_id: str
    event: DetectionEvent
    pose: tuple[float, float, float] | None = None
    observation_station: str | None = None
    media_sha256: str | None = None


@dataclass
class DetectionCache:
    source: str
    dataset: str
    code_version: str
    inference: dict[str, Any]
    frames: list[CachedFrame]
    weights: dict[str, str] | None = None

    def _validate(self) -> None:
        if self.source not in SOURCES or not all(
            isinstance(value, str) and value.strip() for value in (self.dataset, self.code_version)
        ):
            raise ValueError("cache requires source, dataset and code_version")
        if not isinstance(self.inference, dict):
            raise ValueError("inference must be an object")
        if self.source != "simulation" and (
            not isinstance(self.weights, dict) or not self.weights.get("id")
            or not self.weights.get("sha256")
        ):
            raise ValueError("real observations require a weight ID and SHA-256")
        ids: set[str] = set()
        for frame in self.frames:
            event = frame.event
            if (not isinstance(frame.media_id, str) or not frame.media_id.strip()
                    or type(event.frame_id) is not int or event.frame_id < 0):
                raise ValueError("cache frame requires media_id and a nonnegative integer frame_id")
            if event.event_id in ids:
                raise ValueError(f"duplicate observation ID: {event.event_id}")
            ids.add(event.event_id)
            expected = observation_id(self.source, self.dataset, frame.media_id, event.frame_id)
            if event.event_id != expected:
                raise ValueError(f"observation ID does not match input: {event.event_id}")
            if frame.pose is not None and (
                len(frame.pose) != 3 or not all(math.isfinite(x) for x in frame.pose)
            ):
                raise ValueError("pose must contain finite x, y, yaw")
            if event.timestamp_s is not None and not math.isfinite(event.timestamp_s):
                raise ValueError("timestamp_s must be finite")
            if event.timestamp is not None and not isinstance(event.timestamp, str):
                raise ValueError("timestamp must be a string or null")

    def save(self, path: str | Path) -> Path:
        """Write a new cache, leaving an existing output intact."""
        self._validate()
        payload = {
            "schema_version": 1,
            "source": self.source,
            "dataset": self.dataset,
            "code_version": self.code_version,
            "inference": self.inference,
            "weights": self.weights,
            "frames": [
                {
                    "media_id": frame.media_id,
                    "media_sha256": frame.media_sha256,
                    "pose": frame.pose,
                    "observation_station": frame.observation_station,
                    "event": frame.event.to_dict(),
                }
                for frame in self.frames
            ],
        }
        encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".tmp",
                                    prefix=".detection_cache_", dir=path.parent, delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(encoded + "\n")
            # Publish the finished file without replacing an existing destination.
            if os.name == "nt":
                os.rename(temporary, path)
                temporary = None
            else:
                os.link(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink()
        return path

    @classmethod
    def load(cls, path: str | Path) -> DetectionCache:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or raw.get("schema_version") != 1:
            raise ValueError("unsupported detection cache version")
        try:
            frames = []
            for row in raw["frames"]:
                event = row["event"]
                if type(event["frame_id"]) is not int or not isinstance(event["detections"], list):
                    raise ValueError("frame_id must be an integer and detections must be an array")
                pose = row.get("pose")
                frames.append(CachedFrame(
                    row["media_id"],
                    DetectionEvent.from_dict({"timestamp": None, **event}),
                    tuple(pose) if pose is not None else None,
                    row.get("observation_station"),
                    row.get("media_sha256"),
                ))
            cache = cls(raw["source"], raw["dataset"], raw["code_version"], raw["inference"],
                        frames, raw.get("weights"))
            cache._validate()
        except (KeyError, TypeError, IndexError) as exc:
            raise ValueError(f"invalid detection cache: {exc}") from exc
        return cache


class CacheReplay:
    """Single media stream indexed by original frame IDs, with no detector fallback."""

    def __init__(self, cache: DetectionCache, media_id: str):
        cache._validate()
        self.stream_id = json.dumps([cache.source, cache.dataset, media_id], ensure_ascii=False)
        self._frames = {
            frame.event.frame_id: deepcopy(frame)
            for frame in cache.frames if frame.media_id == media_id
        }
        if not self._frames:
            raise ValueError(f"media ID is missing from cache: {media_id}")

    def read(self, frame_id: int) -> CachedFrame:
        return deepcopy(self._frames[frame_id])
