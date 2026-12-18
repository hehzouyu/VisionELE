"""Binary correctness calibration of cached, post-NMS detection boxes."""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, replace
from pathlib import Path

from ..integration.detection_cache import DetectionCache
from ..integration.schema import CLASS_NAMES, BBox, DetectionEvent

METHOD = "binary_score_temperature_v1"
EPSILON = 1e-12
IOU_THRESHOLD = 0.5
BINS = 10
THRESHOLDS = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9)
TEMPERATURE_BOUNDS = (0.05, 20.0)
MIN_PER_OUTCOME = 10
ROLES = ("calibration", "validation", "test")


def canonical_hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def score_logit(score: float) -> float:
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("score must be finite and in [0, 1]")
    score = min(1 - EPSILON, max(EPSILON, score))
    return math.log(score) - math.log1p(-score)


def sigmoid(value: float) -> float:
    if math.isnan(value):
        raise ValueError("invalid sigmoid input")
    if value >= 0:
        return 1 / (1 + math.exp(-value))
    exp_value = math.exp(value)
    return exp_value / (1 + exp_value)


def calibrated_score(score: float, temperature: float) -> float:
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    return sigmoid(score_logit(score) / temperature)


@dataclass(frozen=True)
class GroundTruth:
    truth_id: str
    class_id: int
    bbox: BBox
    ignore: bool = False


@dataclass(frozen=True)
class Match:
    prediction_id: str
    raw_confidence: float
    predicted_class_id: int
    truth_id: str | None
    truth_class_id: int | None
    iou: float
    y: int | None
    outcome: str


def _valid_box(box: BBox) -> bool:
    return (len(box) == 4 and all(map(math.isfinite, box))
            and box[2] > box[0] and box[3] > box[1])


def box_iou(a: BBox, b: BBox) -> float:
    if not _valid_box(a) or not _valid_box(b):
        return 0.0
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1]))
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return intersection / (area_a + area_b - intersection)


def match_frame(event: DetectionEvent, truths: list[GroundTruth]) -> list[Match]:
    if len({t.truth_id for t in truths}) != len(truths):
        raise ValueError(f"duplicate truth IDs in {event.event_id}")
    for truth in truths:
        if (truth.class_id not in CLASS_NAMES or not truth.truth_id
                or type(truth.ignore) is not bool or not _valid_box(truth.bbox)):
            raise ValueError(f"invalid ground truth {truth.truth_id!r} in {event.event_id}")
    used: set[str] = set()
    matches = []
    ranked = sorted(enumerate(event.detections), key=lambda pair: (-pair[1].confidence, pair[0]))
    for index, pred in ranked:
        prediction_id = f"{event.event_id}:{index}"
        if not _valid_box(pred.bbox):
            matches.append(Match(prediction_id, pred.confidence, pred.class_id,
                                 None, None, 0.0, 0, "invalid_prediction_box"))
            continue
        overlaps = [(box_iou(pred.bbox, t.bbox), t) for t in truths]
        overlaps.sort(key=lambda row: (-row[0], row[1].truth_id))
        same = [(iou, t) for iou, t in overlaps if iou >= IOU_THRESHOLD and t.class_id == pred.class_id]
        positives = [(iou, t) for iou, t in same if not t.ignore]
        available = next(((iou, t) for iou, t in positives if t.truth_id not in used), None)
        if available is not None:
            iou, truth = available
            used.add(truth.truth_id)
            outcome, y = "matched", 1
        elif positives:
            iou, truth = positives[0]
            outcome, y = "duplicate", 0
        elif same:
            iou, truth = same[0]
            outcome, y = "ignored_truth", None
        else:
            iou, truth = overlaps[0] if overlaps else (0.0, None)
            if iou <= 0:
                truth = None
            outcome = "wrong_class" if iou >= IOU_THRESHOLD else "unmatched"
            y = 0
        matches.append(Match(prediction_id, pred.confidence, pred.class_id,
                             truth.truth_id if truth else None, truth.class_id if truth else None,
                             iou, y, outcome))
    return matches


def validate_partition(rows: list[dict], excluded_groups: set[str], excluded_hashes: set[str],
                       *, required_roles: tuple[str, ...] = ROLES) -> None:
    seen: dict[tuple[str, str], str] = {}
    events: set[str] = set()
    for row in rows:
        role = row["role"]
        if role not in ROLES:
            raise ValueError(f"invalid role: {role}")
        event_id = row["event_id"]
        if not event_id or event_id in events:
            raise ValueError(f"missing or duplicate event ID: {event_id}")
        events.add(event_id)
        groups = row["groups"]
        if not isinstance(groups, list) or not groups or not all(
            isinstance(group, str) and group.strip() and group.lower() != "unknown" for group in groups
        ):
            raise ValueError(f"verified source groups required: {event_id}")
        digest = row["media_sha256"]
        if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
            raise ValueError(f"invalid media SHA-256: {event_id}")
        if set(groups) & excluded_groups or digest in excluded_hashes:
            raise ValueError(f"excluded historical data: {event_id}")
        for key in [("group", group) for group in groups] + [("sha256", digest)]:
            if seen.setdefault(key, role) != role:
                raise ValueError(f"group or media spans roles: {key[1]}")
    if set(seen.values()) != set(required_roles):
        raise ValueError(f"exactly these roles must have verified inputs: {', '.join(required_roles)}")


def fit_temperature(matches: list[Match], *, role: str) -> dict:
    if role != "calibration":
        raise ValueError("temperature may only be fit on the calibration role")
    labeled = [(score_logit(m.raw_confidence), m.y) for m in matches if m.y is not None]
    positive = sum(y == 1 for _, y in labeled)
    negative = len(labeled) - positive
    result = {
        "method": METHOD, "optimizer": "bisection_of_convex_nll_derivative_in_inverse_temperature",
        "temperature_bounds": list(TEMPERATURE_BOUNDS), "epsilon": EPSILON,
        "min_per_outcome": MIN_PER_OUTCOME, "positive": positive, "negative": negative,
        "sample_count": len(labeled), "temperature": None, "converged": False, "iterations": 0,
    }
    if min(positive, negative) < MIN_PER_OUTCOME:
        return dict(result, status="insufficient_outcomes")

    def derivative(beta: float) -> float:
        return math.fsum(z * (sigmoid(beta * z) - y) for z, y in labeled) / len(labeled)

    def nll(beta: float) -> float:
        logits = [(1 - 2 * y) * beta * z for z, y in labeled]
        return math.fsum(max(v, 0) + math.log1p(math.exp(-abs(v))) for v in logits) / len(logits)

    lo, hi = 1 / TEMPERATURE_BOUNDS[1], 1 / TEMPERATURE_BOUNDS[0]
    if all(z == 0 for z, _ in labeled):
        return dict(result, status="unidentifiable")
    if derivative(lo) >= 0 or derivative(hi) <= 0:
        boundary = lo if derivative(lo) >= 0 else hi
        return dict(result, status="boundary_optimum", boundary_temperature=1 / boundary,
                    boundary_nll=nll(boundary))
    for iteration in range(1, 101):
        mid = (lo + hi) / 2
        if derivative(mid) > 0:
            hi = mid
        else:
            lo = mid
        if hi - lo < 1e-10:
            beta = (lo + hi) / 2
            return dict(result, status="ok", converged=True, iterations=iteration, temperature=1 / beta,
                        raw_nll=nll(1.0), fitted_nll=nll(beta))
    return dict(result, status="did_not_converge", iterations=100)


def reliability(scores: list[tuple[float, int]], *, equal_count: bool) -> list[dict]:
    bins: list[list] = [[] for _ in range(BINS)]
    if equal_count:
        ordered = sorted(scores, key=lambda item: item[0])
        n = len(ordered)
        for index in range(BINS):
            bins[index] = ordered[index * n // BINS:(index + 1) * n // BINS]
    else:
        for score, y in scores:
            bins[min(int(score * BINS), BINS - 1)].append((score, y))
    return [
        {"bin": i, "n": len(bucket),
         "mean_confidence": math.fsum(s for s, _ in bucket) / len(bucket) if bucket else None,
         "accuracy": sum(y for _, y in bucket) / len(bucket) if bucket else None}
        for i, bucket in enumerate(bins)
    ]


def evaluate(matches: list[Match], truth_count: int, temperature: float | None = None) -> dict:
    rows = [(m.raw_confidence if temperature is None else calibrated_score(m.raw_confidence, temperature),
             m.y) for m in matches if m.y is not None]
    n = len(rows)
    bins = {name: reliability(rows, equal_count=name == "equal_count")
            for name in ("equal_width", "equal_count")}
    sweep = []
    for threshold in THRESHOLDS:
        accepted = [y for s, y in rows if s >= threshold]
        tp, selected = sum(accepted), len(accepted)
        sweep.append({"threshold": threshold, "tp": tp, "fp": selected - tp, "fn": truth_count - tp,
                      "precision": tp / selected if selected else None,
                      "recall": tp / truth_count if truth_count else None})
    def loss(score: float, y: int) -> float:
        clipped = min(1 - EPSILON, max(EPSILON, score))
        return -math.log(clipped) if y else -math.log1p(-clipped)
    return {
        "predictions": len(matches), "scored_predictions": n, "correct": sum(y for _, y in rows),
        "incorrect": sum(1 - y for _, y in rows), "ignored": len(matches) - n, "ground_truth": truth_count,
        "brier": math.fsum((p - y) ** 2 for p, y in rows) / n if n else None,
        "nll": math.fsum(loss(p, y) for p, y in rows) / n if n else None,
        "ece": {name: math.fsum(
            b["n"] * abs(b["mean_confidence"] - b["accuracy"]) for b in groups if b["n"]
        ) / n if n else None for name, groups in bins.items()},
        "bins": bins, "threshold_sweep": sweep,
    }


def detector_signature(cache: DetectionCache) -> str:
    keys = ("family", "imgsz", "conf", "iou", "max_det", "half", "ca", "ca_layer_index", "ultralytics")
    return canonical_hash({"weight": cache.weights["sha256"],
                           "inference": {k: cache.inference.get(k) for k in keys}})


def load_calibrator(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    body = {key: value for key, value in data.items() if key != "calibrator_hash"}
    fit = body["fit"]
    if (data.get("calibrator_hash") != canonical_hash(body) or data.get("method") != METHOD
            or fit.get("status") != "ok" or fit.get("converged") is not True
            or not TEMPERATURE_BOUNDS[0] < fit["temperature"] < TEMPERATURE_BOUNDS[1]):
        raise ValueError("not a verified, successful frozen calibrator")
    return data


def apply_calibrator(cache: DetectionCache, calibrator_path: Path,
                     frozen_split: dict | None = None) -> DetectionCache:
    data = load_calibrator(calibrator_path)
    if data.get("frozen_split_hash") is not None or frozen_split is not None:
        if (frozen_split is None or data.get("frozen_split_hash") != canonical_hash(frozen_split)
                or data.get("grouping_version") != frozen_split.get("grouping_version")):
            raise ValueError("frozen split or grouping version differs from the calibrator")
    if cache.source == "simulation" or detector_signature(cache) != data["detector_signature"]:
        raise ValueError("cache detector signature differs from frozen calibrator")
    if "calibration" in cache.inference or any(
        d.calibrated_probability is not None for f in cache.frames for d in f.event.detections
    ):
        raise ValueError("apply to the original raw cache")
    metadata = {
        "calibration_id": data["calibration_id"], "calibration_method": METHOD,
        "calibration_dataset": data["calibration_dataset"], "calibrator_hash": data["calibrator_hash"],
        "evidence_source": "calibrated_probability",
    }
    frames = []
    for frame in cache.frames:
        detections = [replace(
            det, calibrated_probability=calibrated_score(det.raw_confidence, data["fit"]["temperature"]),
            **metadata,
        ) for det in frame.event.detections]
        frames.append(replace(frame, event=replace(frame.event, detections=detections)))
    return replace(cache, frames=frames, inference=dict(cache.inference, calibration=metadata))
