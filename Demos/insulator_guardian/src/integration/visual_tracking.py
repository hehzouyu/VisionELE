"""Associate real-frame detections with motion-compensated sparse optical flow."""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from uuid import uuid4

import cv2
import numpy as np

from .schema import Detection


@dataclass(frozen=True)
class TrackingConfig:
    orb_features: int = 2000
    ratio: float = 0.75
    ransac_px: float = 3.0
    min_inliers: int = 5
    max_corners: int = 40
    quality: float = 0.01
    min_distance: int = 4
    context_pad: int = 35
    grabcut_iterations: int = 5
    seed: int = 42
    erosion_size: int = 3
    lk_window: int = 19
    lk_level: int = 2
    fb_px: float = 1.0
    min_tracks: int = 4
    min_fraction: float = 0.35
    max_gap: int = 90

    def __post_init__(self):
        if not (0 < self.ratio < 1 and 0 < self.quality <= 1 and 0 < self.min_fraction <= 1):
            raise ValueError("invalid visual tracking ratio, corner quality or vote fraction")
        if not (0 < self.min_tracks <= self.max_corners and 3 <= self.min_inliers <= self.orb_features):
            raise ValueError("invalid visual tracking point limits")
        if min(self.ransac_px, self.fb_px, self.grabcut_iterations, self.max_gap, self.context_pad) <= 0:
            raise ValueError("visual tracking tolerances, gap, context and iterations must be positive")
        if self.min_distance < 0 or self.lk_level < 0 or self.lk_window < 3 or self.erosion_size < 1:
            raise ValueError("invalid visual tracking window or pyramid configuration")


@dataclass
class Track:
    identity: str
    class_id: int
    points: np.ndarray
    threshold: int
    last_seen: int


class VisualTracker:
    def __init__(self, config: TrackingConfig):
        self.cfg = config
        self.orb = cv2.ORB_create(nfeatures=config.orb_features)
        self.reset()

    def reset(self):
        self.gray = None
        self.features = None
        self.frame_id = None
        self.tracks: list[Track] = []

    def _motion(self, current):
        prev_keys, prev_desc = self.features
        keys, desc = current
        if prev_desc is None or desc is None or min(len(prev_desc), len(desc)) < 2:
            return None
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

        def pairs(a, b):
            return {(m.queryIdx, m.trainIdx) for m, n in matcher.knnMatch(a, b, k=2)
                    if m.distance < self.cfg.ratio * n.distance}

        matches = sorted(pairs(prev_desc, desc) & {(j, i) for i, j in pairs(desc, prev_desc)})
        if len(matches) < self.cfg.min_inliers:
            return None
        src = np.float32([prev_keys[i].pt for i, _ in matches])
        dst = np.float32([keys[j].pt for _, j in matches])
        mat, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                                ransacReprojThreshold=self.cfg.ransac_px)
        if mat is not None and mask.sum() >= self.cfg.min_inliers and np.isfinite(mat).all() and np.linalg.det(mat[:, :2]) > 0:
            return mat
        return None

    def _advance(self, gray, points, mat):
        win = self.cfg.lk_window
        params = dict(winSize=(win, win), maxLevel=self.cfg.lk_level)
        prediction = None
        if mat is not None:
            params["flags"] = cv2.OPTFLOW_USE_INITIAL_FLOW
            prediction = cv2.transform(points, mat)
        q, forward, _ = cv2.calcOpticalFlowPyrLK(self.gray, gray, points, prediction, **params)
        prediction = cv2.transform(q, cv2.invertAffineTransform(mat)) if mat is not None else None
        back, reverse, _ = cv2.calcOpticalFlowPyrLK(gray, self.gray, q, prediction, **params)
        x, y = q[:, 0].T
        valid = (forward.ravel() != 0) & (reverse.ravel() != 0)
        valid &= np.linalg.norm(back - points, axis=2).ravel() <= self.cfg.fb_px
        return q[valid & (x >= 0) & (x < gray.shape[1]) & (y >= 0) & (y < gray.shape[0])]

    def _seed(self, color, gray, rect, boxes):
        h, w = gray.shape
        l, t, r, b = rect
        pad = self.cfg.context_pad
        x0, y0 = max(0, l-pad), max(0, t-pad)
        crop = color[y0:min(h, b + pad), x0:min(w, r + pad)]
        labels = np.full(crop.shape[:2], cv2.GC_BGD, np.uint8)
        for left, top, right, bottom in boxes:
            labels[max(0, top - y0):max(0, bottom - y0),
                   max(0, left - x0):max(0, right - x0)] = cv2.GC_PR_BGD
        roi = np.s_[t - y0:b - y0, l - x0:r - x0]
        labels[roi] = cv2.GC_PR_FGD
        mask = np.zeros_like(gray)

        def corners():
            p = cv2.goodFeaturesToTrack(gray, self.cfg.max_corners, self.cfg.quality,
                                        self.cfg.min_distance, mask=mask)
            return p if p is not None else np.empty((0, 1, 2), np.float32)

        if np.any(labels == cv2.GC_BGD):
            model = np.zeros((1, 65), np.float64)
            cv2.setRNGSeed(self.cfg.seed)
            try:
                cv2.grabCut(crop, labels, None, model, model.copy(), self.cfg.grabcut_iterations,
                            cv2.GC_INIT_WITH_MASK)
            except cv2.error:
                pass  # Empty foreground uses the rectangular fallback below.
            else:
                mask[t:b, l:r] = (labels[roi] & 1) * 255
                size = self.cfg.erosion_size
                mask = cv2.erode(mask, np.ones((size, size), np.uint8), borderType=cv2.BORDER_REPLICATE)
                pts = corners()
                if len(pts) >= self.cfg.min_tracks:
                    return pts
        mask[t:b, l:r] = 255
        return corners()

    def update(self, frame_id: int, image, detections: list[Detection]):
        """Attach sequence-local identities. Only actual detections receive identities."""
        if image is None:
            self.reset()
            return
        color = np.asarray(image)
        if color.dtype != np.uint8 or color.ndim not in (2, 3) or not color.size:
            raise ValueError("visual_tracking expects a uint8 grayscale or BGR frame")
        if color.ndim == 2:
            gray = color.copy()
            color = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        elif color.shape[2] == 3:
            gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
        else:
            raise ValueError("visual_tracking expects a grayscale or BGR frame")
        if self.gray is not None and (frame_id != self.frame_id + 1 or gray.shape != self.gray.shape):
            self.reset()
        h, w = gray.shape
        boxes = [np.clip(np.rint(d.bbox), 0, [w, h, w, h]).astype(int)
                 if np.isfinite(d.bbox).all() else (0, 0, 0, 0) for d in detections]
        current = self.orb.detectAndCompute(gray, None)
        mat = self._motion(current) if self.tracks else None
        claims = defaultdict(list)
        keep = []
        for track in self.tracks:
            if frame_id - track.last_seen > self.cfg.max_gap:
                continue
            track.points = self._advance(gray, track.points, mat)
            if len(track.points) < track.threshold:
                continue
            x, y = track.points[:, 0].T
            candidates = []
            for i, det in enumerate(detections):
                l, t, r, b = det.bbox
                votes = np.count_nonzero((x >= l) & (y >= t) & (x < r) & (y < b))
                if votes >= track.threshold and track.class_id == det.class_id:
                    candidates.append(i)
            if len(candidates) == 1:
                claims[candidates[0]].append(track)
            elif not detections:
                keep.append(track)
        for i, det in enumerate(detections):
            if len(claims[i]) == 1:
                track = claims[i][0]
                det.visual_track_id = track.identity
                track.last_seen = frame_id
                keep.append(track)
                continue
            l, t, r, b = boxes[i]
            if l >= r or t >= b:
                continue
            det.visual_track_id = uuid4().hex
            points = self._seed(color, gray, boxes[i], boxes)
            threshold = max(self.cfg.min_tracks, math.ceil(self.cfg.min_fraction * len(points)))
            if len(points) >= threshold:
                keep.append(Track(det.visual_track_id, det.class_id, points, threshold, frame_id))
        self.tracks = keep
        self.frame_id, self.gray, self.features = frame_id, gray, current
