from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.integration.detection_cache import CacheReplay, CachedFrame, DetectionCache, observation_id
from src.integration.pipeline import Frame, InspectionPipeline
from src.integration.schema import Detection, DetectionEvent

SAMPLE = Path(__file__).parent / "fixtures" / "detection_cache_v1.json"


def test_small_simulation_fixture_round_trips(tmp_path):
    cache = DetectionCache.load(SAMPLE)
    assert cache.source == "simulation"
    assert cache.frames[0].event.detections[0].world_xy == (6, 4)
    assert cache.frames[1].event.detections == []
    output = cache.save(tmp_path / "cache.detections.json")
    assert DetectionCache.load(output) == cache
    with pytest.raises(FileExistsError):
        cache.save(output)
    assert DetectionCache.load(output) == cache


def test_optional_metadata_and_raw_scores_round_trip(tmp_path):
    det = Detection(2, 0.73, (0, 1, 12, 14), class_scores={2: 0.73}, logits={0: -1.4, 2: 1.1})
    event = DetectionEvent(observation_id("real_video", "d", "a.webm", 42),
                           42, None, [det], timestamp_s=1.4)
    frame = CachedFrame("a.webm", event, observation_station="station-1")
    cache = DetectionCache("real_video", "d", "test", {"target_fps": 3}, [frame],
                           {"id": "test.pt", "sha256": "1" * 64})
    assert DetectionCache.load(cache.save(tmp_path / "cache.json")) == cache


def test_missing_optional_fields_are_not_manufactured(tmp_path):
    raw = json.loads(SAMPLE.read_text(encoding="utf-8"))
    raw["frames"][0].pop("pose")
    raw["frames"][0]["event"].pop("timestamp")
    path = tmp_path / "optional.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    frame = DetectionCache.load(path).frames[0]
    assert frame.pose is None
    assert frame.event.timestamp is None
    assert frame.event.timestamp_s is None
    assert frame.event.detections[0].logits is None


@pytest.mark.parametrize("key", ["media_id", "event_id", "frame_id", "detections"])
def test_missing_required_fields_are_rejected(tmp_path, key):
    raw = json.loads(SAMPLE.read_text(encoding="utf-8"))
    row = raw["frames"][0]
    (row if key == "media_id" else row["event"]).pop(key)
    path = tmp_path / "missing.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match=key):
        DetectionCache.load(path)


def test_duplicate_observation_id_rejected_on_read_and_write(tmp_path):
    cache = DetectionCache.load(SAMPLE)
    cache.frames.append(cache.frames[0])
    with pytest.raises(ValueError, match="duplicate observation ID"):
        cache.save(tmp_path / "write.json")
    raw = json.loads(SAMPLE.read_text(encoding="utf-8"))
    raw["frames"].append(raw["frames"][0])
    path = tmp_path / "duplicate.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate observation ID"):
        DetectionCache.load(path)


def test_changed_input_cannot_keep_old_id():
    cache = DetectionCache.load(SAMPLE)
    cache.frames[0].event.frame_id = 99
    with pytest.raises(ValueError, match="does not match input"):
        CacheReplay(cache, "corridor-01")


def test_pipeline_replays_cached_events_without_projection_when_pose_unknown(scene):
    cache = DetectionCache.load(SAMPLE)
    original = cache.frames[0]
    original.event.detections[0].world_xy = None
    cache.frames[0] = CachedFrame(original.media_id, original.event)
    replay = CacheReplay(cache, original.media_id)
    pipeline = InspectionPipeline(scene.gridmap, replay=replay)
    event, tasks = pipeline.process(Frame(frame_id=1, pose=scene.start_pose))
    assert event.event_id == original.event.event_id
    assert event.timestamp is None
    assert event.detections[0].world_xy is None
    assert tasks == []
    event.detections.clear()
    assert len(replay.read(1).event.detections) == 1
    assert pipeline.process(Frame(frame_id=2))[0].detections == []
    with pytest.raises(KeyError):
        pipeline.process(Frame(frame_id=3))


def test_pipeline_replays_localized_detection_into_scheduler(open_map):
    replay = CacheReplay(DetectionCache.load(SAMPLE), "corridor-01")
    pipeline = InspectionPipeline(open_map, replay=replay)
    _, tasks = pipeline.process(Frame(frame_id=1))
    assert len(tasks) == 1
    assert tasks[0].reason == "defect_revisit"
