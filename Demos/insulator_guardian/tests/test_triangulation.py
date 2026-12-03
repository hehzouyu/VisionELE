"""多视角定位的退化检查、异常观测过滤和调度接入。"""
import math
from dataclasses import replace

import pytest

from src.integration.coords import CameraModel, world_to_pixel
from src.integration.pipeline import Frame, InspectionPipeline
from src.integration.schema import Detection, DetectionEvent
from src.integration.sim_detector import InsulatorMark, SimulatedDetector
from src.integration.triangulation import DefectTriangulator, RayObservation, TriangulationConfig, triangulate


def _view(camera, pose, point, pixel_offset=(0.0, 0.0)):
    u, v, visible = world_to_pixel(camera, pose, *point)
    assert visible
    return RayObservation.from_pixel(camera, pose, (u + pixel_offset[0], v + pixel_offset[1]))


def test_multiview_fit_ignores_an_outlier_and_recovers_elevation():
    camera = CameraModel(pitch_deg=15, roll_deg=6, mount_x=0.12, mount_y=-0.08)
    point = (4.5, 4.2, 0.85)
    poses = [(1.0, 3.5, 0.10), (1.2, 3.9, 0.10), (1.5, 4.2, 0.10), (1.8, 4.6, -0.10)]
    views = [_view(camera, pose, point) for pose in poses[:3]]
    views.append(_view(camera, poses[3], point, (40, -25)))

    assert triangulate(camera, views, TriangulationConfig()) == pytest.approx(point, abs=1e-8)


def test_rotation_without_baseline_does_not_publish_a_point():
    camera = CameraModel()
    point = (4.5, 4.2, 0.85)
    views = [_view(camera, (1.0, 4.0, yaw), point) for yaw in (0, 0.1, -0.1)]

    assert triangulate(camera, views, TriangulationConfig()) is None


def test_pipeline_waits_for_views_and_uses_the_elevated_xy(open_map):
    camera = CameraModel()
    target = InsulatorMark(4.5, 4.2, class_id=1, z_m=0.85)
    detector = SimulatedDetector([target], camera, conf_jitter=0.0)
    pipe = InspectionPipeline.build(
        {}, {"triangulation": {"enabled": True}}, open_map, detector, ledger_path=None,
    )
    poses = [(1.0, 3.5, 0.10), (1.3, 3.85, 0.10), (1.6, 4.20, 0.10)]
    for frame_id, pose in enumerate(poses[:2], start=1):
        event, created = pipe.process(Frame(frame_id=frame_id, pose=pose))
        assert event.detections[0].world_xy is None
        assert not created

    event, created = pipe.process(Frame(frame_id=3, pose=poses[2]))
    detection = event.detections[0]
    assert detection.world_xyz == pytest.approx((target.x, target.y, target.z_m))
    assert len(created) == 1
    assert detection.world_xy == pytest.approx((target.x, target.y))
    assert Detection.from_dict(detection.to_dict()).world_xyz == pytest.approx(detection.world_xyz)

    pipe.reset()
    event, created = pipe.process(Frame(frame_id=1, pose=poses[0]))
    assert event.detections[0].world_xyz is None
    assert not created


def test_ambiguous_same_frame_observations_do_not_mature_a_track(open_map):
    camera = CameraModel()
    detector = SimulatedDetector([InsulatorMark(4.5, 4.2, class_id=1, z_m=0.85)], camera, conf_jitter=0)

    def duplicate_third_frame(frame):
        observations = detector(frame)
        if frame.frame_id == 3:
            bbox = observations[0].bbox
            observations.append(Detection(1, 0.9, tuple(v + 1.0 for v in bbox)))
        return observations

    pipe = InspectionPipeline.build(
        {}, {"triangulation": {"enabled": True}}, open_map, duplicate_third_frame, ledger_path=None,
    )
    for frame_id, y in enumerate((3.5, 3.85, 4.2), start=1):
        event, created = pipe.process(Frame(frame_id=frame_id, pose=(1.0, y, math.radians(6))))
        assert all(det.world_xyz is None for det in event.detections)
        assert not created


def test_confirmed_track_takes_priority_over_matching_tentative_track():
    camera = CameraModel()
    point = (4.5, 4.2, 0.85)
    tracker = DefectTriangulator(camera, TriangulationConfig())

    def observe(frame_id, y):
        pose = (1.0, y, 0.1)
        u, v = _view(camera, pose, point).pixel
        detection = Detection(1, 0.9, (u - 10, v - 10, u + 10, v + 10))
        tracker.update(DetectionEvent(frame_id=frame_id, detections=[detection]), pose, 0.5)
        return detection

    for frame_id, y in enumerate((3.5, 3.85, 4.2), start=1):
        detection = observe(frame_id, y)
    assert detection.world_xyz == pytest.approx(point)
    confirmed, = tracker.tracks
    stale = replace(confirmed, point=None, views=[confirmed.last_view], last_frame=1)
    next_view = _view(camera, (1.0, 4.6, 0.1), point)
    assert tracker._match_error(stale, next_view) <= tracker.config.max_reprojection_px
    tracker.tracks.insert(0, stale)

    assert observe(4, 4.6).world_xyz == pytest.approx(point)
    assert stale.last_frame == 1
