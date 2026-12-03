import json

import numpy as np
import pytest

from src.integration.pipeline import Frame, InspectionPipeline
from src.integration.schema import Detection, DetectionEvent


@pytest.fixture
def camera_stream(scene, decision_cfg, pipeline_cfg, tmp_path):
    pytest.importorskip("cv2")
    pipeline_cfg["visual_tracking"]["enabled"] = True
    detections = [Detection(0, 1.0, (16, 16, 80, 80))]
    path = tmp_path / "events.jsonl"
    pipe = InspectionPipeline.build(decision_cfg, pipeline_cfg, scene.gridmap,
                                    detector=lambda _: detections, ledger_path=path)
    image = np.random.default_rng(42).integers(0, 256, (96, 96, 3), dtype=np.uint8)
    return pipe, image, detections, path


def test_visual_id_roundtrip_and_gap(camera_stream):
    pipe, image, detections, path = camera_stream
    first = pipe.tick(Frame(1, image)).event.detections[0].visual_track_id
    assert first and detections[0].visual_track_id is None
    second = pipe.tick(Frame(2, image)).event
    assert second.detections[0].visual_track_id == first
    assert DetectionEvent.from_json(second.to_json()).detections[0].visual_track_id == first
    assert json.loads(path.read_text(encoding="utf-8").splitlines()[-1])["event"]["detections"][0]["visual_track_id"] == first
    assert pipe.process(Frame(4, image))[0].detections[0].visual_track_id != first
    missing, _ = pipe.process(Frame(5, None))
    assert "visual_track_id" not in missing.detections[0].to_dict()
    third = pipe.process(Frame(6, image))[0].detections[0].visual_track_id
    pipe.reset()
    assert pipe.process(Frame(7, image))[0].detections[0].visual_track_id != third


def test_ambiguous_visual_candidates_get_new_ids(camera_stream):
    pipe, image, detections, _ = camera_stream
    source = pipe.process(Frame(1, image))[0].detections[0].visual_track_id
    detections.append(Detection(0, 0.9, detections[0].bbox))
    split, _ = pipe.process(Frame(2, image))
    split_ids = {d.visual_track_id for d in split.detections}
    assert len(split_ids) == 2 and source not in split_ids
    detections.pop()
    merged, _ = pipe.process(Frame(3, image))
    assert merged.detections[0].visual_track_id not in split_ids
