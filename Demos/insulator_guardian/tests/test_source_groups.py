from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter
import pytest

from scripts.calibrate_confidence import check_frozen_role, read_partition
from src.integration.detection_cache import DetectionCache
from src.vision.confidence_calibration import METHOD, apply_calibrator, canonical_hash, detector_signature
from src.vision.source_groups import (
    aligned_pixels, freeze_split, groups_from_evidence, hash_candidates, image_features, validate_frozen_split,
)


def photo() -> Image.Image:
    image = Image.new("RGB", (240, 180), "#c7e2f1")
    draw = ImageDraw.Draw(image)
    draw.polygon([(0, 179), (115, 56), (219, 180)], fill="#5a7c32")
    draw.rectangle((25, 10, 43, 164), fill="#503923")
    draw.ellipse((116, 20, 202, 60), fill="#85a29b")
    for y in range(40, 153, 13):
        draw.ellipse((25, y, 119 - y // 3, y + 6), fill="#1a2a35")
    draw.line((30, 32, 218, 100), fill="#172a37", width=6)
    return image


@pytest.mark.parametrize("variant", ["r180", "flip_h", "flip_v", "resize", "crop", "degradation"])
def test_transform_candidate_retrieval(variant):
    original = photo()
    transforms = {
        "r180": lambda im: im.transpose(Image.Transpose.ROTATE_180),
        "flip_h": lambda im: im.transpose(Image.Transpose.FLIP_LEFT_RIGHT),
        "flip_v": lambda im: im.transpose(Image.Transpose.FLIP_TOP_BOTTOM),
        "resize": lambda im: im.resize((120, 90), Image.Resampling.LANCZOS),
        "crop": lambda im: im.crop((24, 18, 216, 162)),
        "degradation": lambda im: ImageEnhance.Contrast(im.filter(ImageFilter.GaussianBlur(1.1))).enhance(0.82),
    }
    variant_image = transforms[variant](original)
    _, a = image_features(original)
    _, b = image_features(variant_image)
    assert (0, 1) in hash_candidates(np.array([a, b])), variant


def test_similar_but_changed_target_is_not_direct_pixel_evidence():
    a = photo()
    b = a.copy()
    ImageDraw.Draw(b).rectangle((25, 50, 110, 66), fill="#d53912")
    rgb_a, _ = image_features(a)
    rgb_b, _ = image_features(b)
    assert aligned_pixels(rgb_a, rgb_b, a.size, b.size) is None


def entry(i, *, role=None, dataset="FBID", status="confirmed", scene=None):
    return {"sha256": f"{i:064x}", "dataset": dataset, "s3_role": role,
            "source_status": status, "scene_id": scene or f"scene-{i}", "video_id": None,
            "evaluation_copy": True, "annotation_status": "verified", "historically_evaluated": False,
            "classes": [0, 2], "truth_boxes": 2}


def freeze(images, edges=(), *, version="v1"):
    return freeze_split(images, groups_from_evidence(images, edges), grouping_version=version,
                        generated_at="2026-12-04T18:00:00+08:00", code_version="test",
                        weight_sha256="a" * 64, annotation_version="test",
                        unresolved_pairs=[(e["left"], e["right"]) for e in edges
                                          if e["status"] == "needs_review"])


def edge(a, b, status="confirmed"):
    return {"left": a, "right": b, "status": status}


def test_group_assignment_excludes_s3_families_review_and_historical_inputs():
    images = {"train": entry(1, role="train"), "related": entry(2),
              "val": entry(3, role="validation"), "val_variant": entry(4),
              "unknown": entry(5, status="needs_review"), "suspect": entry(6),
              "historical": dict(entry(7), historically_evaluated=True)}
    split = freeze(images, [edge("train", "related"), edge("val", "val_variant"),
                            edge("train", "suspect", "needs_review")])
    for path in ("train", "related", "val", "val_variant"):
        assert "s3_train_or_validation_family" in split["images"][path]["reasons"]
    assert "possible_s3_family_needs_review" in split["images"]["suspect"]["reasons"]
    assert "source_or_scene_needs_review" in split["images"]["unknown"]["reasons"]
    assert all(row["role"] is None for row in split["images"].values())


def test_unverified_inventory_only_groups_remain_needs_review():
    split = freeze({"raw": dict(entry(1, status="needs_review"), evaluation_copy=False)})
    group, = split["groups"].values()
    assert group["source_status"] == "needs_review" and group["role"] is None


def test_cplid_idd_byte_duplicates_and_verified_scene_cannot_cross_roles():
    images = {"cplid": entry(1, dataset="CPLID"), "idd": entry(1, dataset="IDD"),
              "same_scene": entry(2, scene="scene-1")}
    split = freeze(images, [edge("cplid", "idd")])
    assert len({r["source_group_id"] for r in split["images"].values()}) == 1
    assert len({r["role"] for r in split["images"].values()}) == 1
    validate_frozen_split(split)
    distinct = freeze({str(i): entry(i) for i in range(30)})
    a, b = next((a, b) for a in distinct["images"].values() for b in distinct["images"].values()
                if a["role"] != b["role"])
    b["sha256"] = a["sha256"]
    with pytest.raises(ValueError, match="sha256 crosses"):
        validate_frozen_split(distinct)


def test_frozen_split_is_deterministic_and_version_is_bound_to_calibrator(tmp_path):
    images = {str(i): entry(i) for i in range(30)}
    stable = freeze(images)
    payload = lambda value: json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True)
    assert payload(stable) == payload(freeze(dict(reversed(list(images.items())))))
    cache = DetectionCache("real_image", "fixture", "test", {}, [],
                           {"id": "fixture", "sha256": "a" * 64})
    body = {"method": METHOD, "fit": {"status": "ok", "converged": True, "temperature": 2.0},
            "detector_signature": detector_signature(cache), "calibration_id": "test",
            "calibration_dataset": "fixture", "frozen_split_hash": canonical_hash(stable),
            "grouping_version": stable["grouping_version"]}
    path = tmp_path / "calibrator.json"
    path.write_text(payload(dict(body, calibrator_hash=canonical_hash(body))), encoding="utf-8")
    assert apply_calibrator(cache, path, stable).inference["calibration"]["calibration_id"] == "test"
    with pytest.raises(ValueError, match="grouping version"):
        apply_calibrator(cache, path, freeze(images, version="changed"))
    with pytest.raises(ValueError, match="grouping version"):
        apply_calibrator(cache, path)


def test_final_test_data_gap_rejected_before_opening_partition_or_annotations(tmp_path):
    split = freeze({"unknown": entry(1, status="needs_review")})
    with pytest.raises(ValueError, match="data_gap for final_test"):
        check_frozen_role(split, "test")
    path = tmp_path / "frozen_split.json"
    path.write_text(json.dumps(split), encoding="utf-8")
    script = Path(__file__).resolve().parents[1] / "scripts" / "calibrate_confidence.py"
    result = subprocess.run(
        [sys.executable, str(script), "evaluate", "--role", "test", "--frozen-split", str(path),
         "--partition", str(tmp_path / "missing_partition.json"), "--annotations",
         str(tmp_path / "missing_labels.json"), "--run-dir", str(tmp_path / "run")],
        capture_output=True, text=True,
    )
    assert result.returncode != 0 and "data_gap for final_test" in result.stderr
    assert not (tmp_path / "run").exists()


def test_partial_partition_can_freeze_calibration_and_validation_without_final_test(tmp_path):
    selected = {}
    for i in range(30):
        candidate = entry(i)
        individual = freeze({str(i): candidate})
        role = individual["images"][str(i)]["role"]
        if role != "final_test" and role not in selected:
            selected[role] = (str(i), candidate)
        if len(selected) == 2:
            break
    split = freeze(dict(selected.values()))
    check_frozen_role(split, "calibration")
    check_frozen_role(split, "validation")
    with pytest.raises(ValueError, match="data_gap"):
        check_frozen_role(split, "test")
    manifest = {
        "audit_status": "verified", "grouping_evidence": "fixture", "s3_exclusion_evidence": "fixture",
        "frozen_split_hash": canonical_hash(split),
        "excluded_groups": [], "excluded_media_sha256": [],
        "cache_hashes": {}, "annotation_hashes": {}, "frames": [],
    }
    for p, row in split["images"].items():
        role = "validation" if row["role"] == "internal_validation" else "calibration"
        file = f"{role}.detections.json"
        manifest["cache_hashes"][file] = "0" * 64
        manifest["annotation_hashes"][role] = "1" * 64
        manifest["frames"].append({"event_id": p, "source_path": p, "role": role,
                                   "source_group_id": row["source_group_id"], "groups": [row["source_group_id"]],
                                   "media_sha256": row["sha256"], "dataset": row["dataset"], "cache": file})
    path = tmp_path / "partition.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    assert read_partition(path, split) == manifest
    with pytest.raises(ValueError, match="does not match"):
        read_partition(path, dict(split, grouping_version="changed"))
