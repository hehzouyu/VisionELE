from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

from src.decision.target_lifecycle import LifecycleConfig, TargetLifecycle
from src.integration.detection_cache import CacheReplay, CachedFrame, DetectionCache, observation_id
from src.integration.schema import Detection, DetectionEvent
from src.vision.confidence_calibration import (
    GroundTruth, Match, calibrated_score, evaluate, fit_temperature, match_frame,
    score_logit, sigmoid, validate_partition,
)

BOX = (0, 0, 10, 10)


@pytest.mark.parametrize("score", [0, 1, 1e-16, 1 - 1e-16, 0.5])
def test_clipped_logit_and_sigmoid_are_stable(score):
    assert math.isfinite(score_logit(score))
    assert 0 <= calibrated_score(score, 1e-8) <= 1
    assert 0 <= calibrated_score(score, 1e8) <= 1
    assert sigmoid(10000) == 1 and sigmoid(-10000) == 0


@pytest.mark.parametrize("score", [-0.1, 1.1, float("nan"), float("inf")])
def test_invalid_score_rejected(score):
    with pytest.raises(ValueError):
        score_logit(score)


@pytest.mark.parametrize("temperature", [0, -1, float("nan"), float("inf")])
def test_temperature_must_be_positive_and_finite(temperature):
    with pytest.raises(ValueError):
        calibrated_score(0.8, temperature)


def test_matching_is_one_to_one_and_class_consistent():
    e = DetectionEvent("e", detections=[Detection(2, 0.5, BOX), Detection(1, 0.99, BOX),
                                        Detection(2, 0.8, BOX), Detection(2, 0.8, BOX)])
    rows = match_frame(e, [GroundTruth("gt", 2, BOX)])
    assert [(r.prediction_id, r.y, r.outcome) for r in rows] == [
        ("e:1", 0, "wrong_class"), ("e:2", 1, "matched"),
        ("e:3", 0, "duplicate"), ("e:0", 0, "duplicate"),
    ]
    assert all(r.iou == 1 and r.truth_id == "gt" for r in rows)


def test_ignore_and_anomalous_boxes():
    event = DetectionEvent("e", detections=[Detection(2, 0.8, BOX), Detection(2, 0.7, (0, 0, 0, 0))])
    ignored, bad = match_frame(event, [GroundTruth("difficult", 2, BOX, True)])
    assert ignored.y is None and ignored.outcome == "ignored_truth"
    assert bad.y == 0 and bad.outcome == "invalid_prediction_box"
    with pytest.raises(ValueError):
        match_frame(event, [GroundTruth("broken-label", 2, (0, 0, 0, 0))])


def test_empty_predictions_and_empty_truth_keep_misses_and_fp():
    empty = match_frame(DetectionEvent("empty"), [GroundTruth("gt", 2, BOX)])
    assert evaluate(empty, 1)["nll"] is None
    assert evaluate(empty, 1)["threshold_sweep"][0]["fn"] == 1
    fp = match_frame(DetectionEvent("empty-truth", detections=[Detection(2, 0.8, BOX)]), [])
    assert evaluate(fp, 0)["threshold_sweep"][0]["fp"] == 1
    assert evaluate([], 0)["scored_predictions"] == 0


@pytest.mark.parametrize("overlap", ["group", "sha256", "excluded"])
def test_partition_rejects_leakage(overlap):
    rows = [{"event_id": f"e{i}", "role": role, "groups": [f"video-{i}"], "media_sha256": f"{i:064x}"}
            for i, role in enumerate(("calibration", "validation", "test"))]
    excluded = set()
    if overlap == "group":
        rows[2]["groups"] = rows[0]["groups"]
    elif overlap == "sha256":
        rows[2]["media_sha256"] = rows[0]["media_sha256"]
    else:
        excluded = {"video-2"}
    with pytest.raises(ValueError):
        validate_partition(rows, excluded, set())


def test_fit_is_calibration_only_deterministic_and_records_boundary_failure():
    matches = [Match(str(i), 0.8, 2, None, None, 0, int(i < 20), "fixture") for i in range(30)]
    with pytest.raises(ValueError, match="only be fit"):
        fit_temperature(matches, role="test")
    fit = fit_temperature(matches, role="calibration")
    assert fit == fit_temperature(matches, role="calibration")
    assert fit["converged"] and fit["fitted_nll"] < fit["raw_nll"]
    assert calibrated_score(0.8, fit["temperature"]) == pytest.approx(2 / 3)
    assert fit_temperature(matches[:2], role="calibration")["status"] == "insufficient_outcomes"
    perfect = [replace(m, raw_confidence=0.9 if m.y else 0.1) for m in matches]
    endpoint = fit_temperature(perfect, role="calibration")
    assert endpoint["status"] == "boundary_optimum" and endpoint["temperature"] is None


def test_lifecycle_prefers_raw_unless_calibrated_evidence_is_explicit():
    raw = Detection(2, 0.9, BOX, world_xy=(1, 1))
    derived = replace(raw, calibrated_probability=0.4, calibration_id="synthetic",
                      calibration_method="binary_score_temperature_v1",
                      evidence_source="calibrated_probability", calibration_dataset="fixture",
                      calibrator_hash="a" * 64)
    assert Detection.from_dict(derived.to_dict()).raw_confidence == raw.confidence
    default = TargetLifecycle(LifecycleConfig())
    explicit = TargetLifecycle(LifecycleConfig(evidence_source="calibrated_probability"))
    default.update(DetectionEvent("a", detections=[derived], timestamp_s=0))
    explicit.update(DetectionEvent("a", detections=[derived], timestamp_s=0))
    assert next(iter(default.tracks.values())).class_evidence == {2: 0.9}
    assert not explicit.tracks
    explicit.update(DetectionEvent("b", frame_id=1, detections=[raw], timestamp_s=1))
    assert explicit.log[-1]["reason"] == "missing_calibrated_probability"
    explicit.update(DetectionEvent("c", frame_id=2, detections=[
        replace(derived, calibrated_probability=0.6),
    ], timestamp_s=2))
    assert next(iter(explicit.tracks.values())).class_evidence == {2: 0.6}


def test_cli_freezes_then_evaluates_once_and_applies_without_mutating_raw(tmp_path):
    """All frames and labels here are synthetic software fixtures."""
    manifest = {
        "audit_status": "verified", "grouping_evidence": "synthetic fixture",
        "s3_exclusion_evidence": "synthetic fixture", "frames": [],
        "excluded_groups": [], "excluded_media_sha256": [], "annotation_hashes": {}, "cache_hashes": {},
    }
    for number, role in enumerate(("calibration", "validation", "test"), 1):
        source, dataset, media = "real_video", "fixture", f"{role}.webm"
        digest = f"{number:064x}"
        cache_name = f"{role}.detections.json"
        frames, labels = [], {}
        for i in range(30):
            event_id = observation_id(source, dataset, media, i)
            event = DetectionEvent(event_id, i, None, [Detection(2, 0.8, BOX)], i * 0.5)
            frames.append(CachedFrame(media, event, media_sha256=digest))
            labels[event_id] = [{"truth_id": "t", "class_id": 2, "bbox": BOX}] if i < 20 else []
            manifest["frames"].append({"event_id": event_id, "role": role, "groups": [media],
                                       "media_sha256": digest, "dataset": dataset, "cache": cache_name})
        cache = DetectionCache(source, dataset, "test", {"imgsz": 640}, frames,
                               {"id": "fixture", "sha256": "a" * 64})
        cache_path = cache.save(tmp_path / cache_name)
        manifest["cache_hashes"][cache_name] = hashlib.sha256(cache_path.read_bytes()).hexdigest()
        encoded = json.dumps(labels).encode("utf-8")
        (tmp_path / f"{role}.json").write_bytes(encoded)
        manifest["annotation_hashes"][role] = hashlib.sha256(encoded).hexdigest()

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    script = Path(__file__).resolve().parents[1] / "scripts" / "calibrate_confidence.py"
    run = tmp_path / "run"

    def command(sub, role, *additional):
        return subprocess.run(
            [sys.executable, str(script), sub, "--partition", str(manifest_path),
             "--annotations", str(tmp_path / f"{role}.json"), "--run-dir", str(run), *additional],
            capture_output=True, text=True,
        )

    fit = command("fit", "calibration")
    assert fit.returncode == 0, fit.stderr
    assert command("evaluate", "test", "--role", "test").returncode != 0
    validation = command("evaluate", "validation", "--role", "validation")
    assert validation.returncode == 0, validation.stderr
    test = command("evaluate", "test", "--role", "test")
    assert test.returncode == 0, test.stderr
    assert command("evaluate", "test", "--role", "test").returncode != 0
    assert (run / "test" / "reliability.png").stat().st_size > 0
    result = json.loads((run / "test" / "metrics.json").read_text())
    assert result["by_dataset"]["fixture"]["calibrated"]["correct"] == 20
    raw_path = tmp_path / "test.detections.json"
    original = raw_path.read_bytes()
    outputs = [tmp_path / f"derived{i}.detections.json" for i in range(2)]
    for output in outputs:
        apply = subprocess.run([sys.executable, str(script), "apply", "--cache", str(raw_path),
                                "--calibrator", str(run / "calibrator.json"), "--output", str(output)],
                               capture_output=True, text=True)
        assert apply.returncode == 0, apply.stderr
    assert raw_path.read_bytes() == original
    assert outputs[0].read_bytes() == outputs[1].read_bytes()
    cached = DetectionCache.load(outputs[0])
    det = CacheReplay(cached, "test.webm").read(0).event.detections[0]
    assert det.raw_confidence == det.confidence == 0.8
    assert det.calibrated_probability == pytest.approx(2 / 3)
    assert det.logits is None
