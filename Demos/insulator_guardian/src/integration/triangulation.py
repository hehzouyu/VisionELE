"""用已标定相机和已知位姿，对跨帧缺陷观测做三维定位。"""
from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations
from typing import Sequence

import numpy as np

from .coords import CameraModel, pixel_to_world_ray, world_to_pixel
from .schema import DetectionEvent


@dataclass(frozen=True)
class TriangulationConfig:
    enabled: bool = False
    min_views: int = 3
    min_baseline_m: float = 0.20
    min_parallax_deg: float = 2.0
    max_reprojection_px: float = 5.0
    association_margin_px: float = 1.5
    min_range_m: float = 0.25
    max_range_m: float = 10.0
    min_height_m: float = -0.10
    max_height_m: float = 5.0
    max_track_age_frames: int = 90
    max_views: int = 8
    max_tracks: int = 24

    @classmethod
    def from_dict(cls, values: dict | None) -> "TriangulationConfig":
        return cls(**(values or {}))

    def __post_init__(self) -> None:
        if not 2 <= self.min_views <= self.max_views or self.max_tracks < 1 or self.max_track_age_frames < 1:
            raise ValueError("triangulation requires 2 <= min_views <= max_views and positive track limits")
        if not (
            0.0 < self.min_baseline_m
            and 0.0 < self.min_parallax_deg < 90.0
            and 0.0 < self.max_reprojection_px
            and 0.0 < self.association_margin_px < math.inf
            and 0.0 < self.min_range_m < self.max_range_m
            and self.min_height_m < self.max_height_m
        ):
            raise ValueError("invalid triangulation geometry limits")


@dataclass(frozen=True)
class RayObservation:
    pose: tuple[float, float, float]
    pixel: tuple[float, float]
    origin: np.ndarray
    direction: np.ndarray

    @classmethod
    def from_pixel(
        cls, camera: CameraModel, pose: Sequence[float], pixel: tuple[float, float],
    ) -> "RayObservation":
        x, y, yaw = map(float, pose[:3])
        origin, direction = pixel_to_world_ray(camera, (x, y, yaw), *pixel)
        return cls((x, y, yaw), pixel, origin, direction)


def _fit_rays(views: Sequence[RayObservation]) -> np.ndarray | None:
    # 最小化到各观测直线的垂距平方和。
    directions = np.stack([view.direction for view in views])
    origins = np.stack([view.origin for view in views])
    projectors = np.eye(3) - directions[:, :, None] * directions[:, None, :]
    try:
        return np.linalg.solve(projectors.sum(axis=0), (projectors @ origins[:, :, None]).sum(axis=0))[:, 0]
    except np.linalg.LinAlgError:
        return None


def _pixel_error(camera: CameraModel, view: RayObservation, point: np.ndarray) -> float:
    u, v, visible = world_to_pixel(camera, view.pose, *point)
    return math.hypot(u - view.pixel[0], v - view.pixel[1]) if visible else math.inf


def _inliers(
    camera: CameraModel, views: Sequence[RayObservation], point: np.ndarray, config: TriangulationConfig,
) -> tuple[list[int], float]:
    if not np.isfinite(point).all() or not config.min_height_m <= point[2] <= config.max_height_m:
        return [], math.inf
    indices, squared_error = [], 0.0
    for index, view in enumerate(views):
        depth = float((point - view.origin) @ view.direction)
        if config.min_range_m <= depth <= config.max_range_m:
            error = _pixel_error(camera, view, point)
            if error <= config.max_reprojection_px:
                indices.append(index)
                squared_error += error * error
    return indices, squared_error


def triangulate(
    camera: CameraModel, views: Sequence[RayObservation], config: TriangulationConfig,
) -> tuple[float, float, float] | None:
    """枚举小窗口中的双视角假设，按重投影内点数筛选并重拟合。"""
    if len(views) < config.min_views:
        return None
    cos_parallax = math.cos(math.radians(config.min_parallax_deg))
    pairs = [
        (i, j) for i, j in combinations(range(len(views)), 2)
        if np.linalg.norm(views[i].origin - views[j].origin) >= config.min_baseline_m
        and abs(float(views[i].direction @ views[j].direction)) <= cos_parallax
    ]
    best: list[int] = []
    best_error = math.inf
    for i, j in pairs:
        point = _fit_rays((views[i], views[j]))
        if point is None:
            continue
        indices, error = _inliers(camera, views, point, config)
        if i in indices and j in indices and (len(indices), -error) > (len(best), -best_error):
            best, best_error = indices, error
    if len(best) < config.min_views:
        return None
    point = _fit_rays([views[i] for i in best])
    if point is None:
        return None
    indices, _ = _inliers(camera, views, point, config)
    if len(indices) < config.min_views or not any(i in indices and j in indices for i, j in pairs):
        return None
    x, y, z = point
    return float(x), float(y), float(z)


@dataclass
class _Track:
    class_id: int
    last_frame: int
    last_view: RayObservation
    views: list[RayObservation]
    point: tuple[float, float, float] | None = None


class DefectTriangulator:
    """按三维验证、重投影距离和帧连续性匹配静态缺陷。"""

    def __init__(self, camera: CameraModel, config: TriangulationConfig):
        self.camera = camera
        self.config = config
        self.tracks: list[_Track] = []

    def reset(self) -> None:
        self.tracks.clear()

    def _match_error(self, track: _Track, view: RayObservation) -> float:
        config = self.config
        if track.point is not None:
            point = np.asarray(track.point)
        else:
            # 未知深度时，用旧视线有限深度区间内最靠近当前视线的点检验重投影。
            prior = track.last_view
            delta = prior.origin - view.origin
            cosine = float(prior.direction @ view.direction)
            denominator = 1.0 - cosine * cosine
            depth = config.max_range_m
            if denominator > np.finfo(float).eps:
                depth = (cosine * (view.direction @ delta) - prior.direction @ delta) / denominator
            point = prior.origin + float(np.clip(depth, config.min_range_m, config.max_range_m)) * prior.direction
        depth = float((point - view.origin) @ view.direction)
        if not config.min_range_m <= depth <= config.max_range_m:
            return math.inf
        return _pixel_error(self.camera, view, point)

    def _preferred_track(self, candidates: list[tuple[float, int]], frame_id: int) -> tuple[float, int] | None:
        confirmed = [item for item in candidates if self.tracks[item[1]].point is not None]
        ranked = sorted(confirmed or candidates)
        if len(ranked) == 1 or ranked[1][0] - ranked[0][0] >= self.config.association_margin_px:
            return ranked[0]
        if not confirmed:
            # 分数相近时，仅相邻帧持续命中的暂定轨迹可以胜过间断的竞争轨迹。
            recent = [
                item for item in ranked if self.tracks[item[1]].last_frame == frame_id - 1
                and item[0] - ranked[0][0] < self.config.association_margin_px
            ]
            if len(recent) == 1:
                return recent[0]
        return None

    def update(self, event: DetectionEvent, pose: Sequence[float], min_confidence: float) -> None:
        config = self.config
        frame_id = event.frame_id
        self.tracks = [
            track for track in self.tracks if 0 <= frame_id - track.last_frame <= config.max_track_age_frames
        ]
        observations = [
            (det, RayObservation.from_pixel(self.camera, pose, det.center))
            for det in event.defect_detections(min_confidence)
            if det.world_xy is None and all(math.isfinite(v) for v in (*pose[:3], *det.center))
        ]
        proposals: dict[int, list[tuple[float, int]]] = {}
        new_tracks: list[_Track] = []
        for detection_index, (det, view) in enumerate(observations):
            candidates = []
            for index, track in enumerate(self.tracks):
                if det.class_id == track.class_id:
                    error = self._match_error(track, view)
                    if error <= config.max_reprojection_px:
                        candidates.append((error, index))
            if not candidates:
                new_tracks.append(_Track(det.class_id, frame_id, view, [view]))
                continue
            preferred = self._preferred_track(candidates, frame_id)
            if preferred is not None:
                error, track_index = preferred
                proposals.setdefault(track_index, []).append((error, detection_index))

        for track_index, candidates in proposals.items():
            ranked = sorted(candidates)
            if len(ranked) > 1 and ranked[1][0] - ranked[0][0] < config.association_margin_px:
                continue
            det, view = observations[ranked[0][1]]
            track = self.tracks[track_index]
            if frame_id == track.last_frame:
                continue
            track.last_frame = frame_id
            track.last_view = view
            if all(np.linalg.norm(view.origin - prior.origin) >= config.min_baseline_m for prior in track.views):
                track.views = [*track.views, view][-config.max_views:]
                point = triangulate(self.camera, track.views, config)
                if point is not None:
                    track.point = point
            if track.point is not None and self._match_error(track, view) <= config.max_reprojection_px:
                det.world_xyz = track.point
                det.world_xy = track.point[:2]

        self.tracks.extend(new_tracks[:config.max_tracks - len(self.tracks)])

    def height_near(self, x: float, y: float, radius: float) -> float | None:
        heights = [
            point[2] for track in self.tracks if (point := track.point) is not None
            and math.hypot(point[0] - x, point[1] - y) <= radius
        ]
        return heights[0] if len(heights) == 1 else None
