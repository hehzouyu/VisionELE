"""巡检调度（D4）：任务队列 + 缺陷事件触发 + 复检机位生成。

调度口径
--------
- 队列分两段：**缺陷复检优先**（``defect_revisit``），其次常规巡检点（``inspection``）；
- 收到含 ``flashover`` / ``broken`` 且置信度 ≥ 阈值的 ``DetectionEvent`` 时，
  在缺陷点周围 ``revisit_range`` 的一圈机位里挑一个「可通行、能看见缺陷、
  离当前位姿最近」的位置，生成任务点；
- 同一处缺陷在 ``dedupe_radius`` 内已有待执行任务、或已经复检过时，
  不再重复入队（按**缺陷点位置**判重，而不是按机位判重）。
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

from ..integration.schema import DetectionEvent, TaskPoint
from .map import GridMap


@dataclass
class SchedulerConfig:
    defect_confidence: float = 0.5
    revisit_range: float = 3.0
    view_angles: int = 24
    dedupe_radius: float = 1.0
    max_queue: int = 64
    # 连续确认帧数：同一个缺陷点要在滑动窗口内被 K 个不同帧看到才建任务。
    # 1 = 关闭确认（旧行为）；2~3 配合 confirm_window 可抑制瞬态误检。
    confirm_frames: int = 1
    # 滑动确认时间窗（帧）：0 = 不过期（旧行为）；>0 时只保留 [frame_id - W, frame_id] 内的观测。
    confirm_window: int = 0
    # 跨帧候选关联半径（米）。0 时沿用任务去重半径。
    confirm_radius: float = 0.0
    # 空间 Log-Odds 贝叶斯信念更新与视锥负观测消警（默认关闭以保持单帧单测向后兼容）。
    use_belief: bool = False
    belief_hit: float = 1.2
    belief_miss: float = 0.45
    belief_spawn: float = 2.0
    belief_cancel: float = -0.5
    belief_max: float = 3.5
    # 幽灵复检被负观测核销后的空间隔离冷却帧数（0 = 不隔离）。
    quarantine_frames: int = 150
    # 防饥饿配额：连续完成多少个缺陷复检任务后强制穿插 1 个常规巡检任务（0 = 不限制）。
    max_consecutive_defects: int = 0

    @classmethod
    def from_dict(cls, cfg: dict | None) -> "SchedulerConfig":
        cfg = cfg or {}
        defaults = cls()
        return cls(
            defect_confidence=float(cfg.get("defect_confidence", defaults.defect_confidence)),
            revisit_range=float(cfg.get("revisit_range", defaults.revisit_range)),
            view_angles=int(cfg.get("view_angles", defaults.view_angles)),
            dedupe_radius=float(cfg.get("dedupe_radius", defaults.dedupe_radius)),
            max_queue=int(cfg.get("max_queue", defaults.max_queue)),
            confirm_frames=int(cfg.get("confirm_frames", defaults.confirm_frames)),
            confirm_window=int(cfg.get("confirm_window", defaults.confirm_window)),
            confirm_radius=float(cfg.get("confirm_radius", defaults.confirm_radius)),
            use_belief=bool(cfg.get("use_belief", defaults.use_belief)),
            belief_hit=float(cfg.get("belief_hit", defaults.belief_hit)),
            belief_miss=float(cfg.get("belief_miss", defaults.belief_miss)),
            belief_spawn=float(cfg.get("belief_spawn", defaults.belief_spawn)),
            belief_cancel=float(cfg.get("belief_cancel", defaults.belief_cancel)),
            belief_max=float(cfg.get("belief_max", defaults.belief_max)),
            quarantine_frames=int(cfg.get("quarantine_frames", defaults.quarantine_frames)),
            max_consecutive_defects=int(
                cfg.get("max_consecutive_defects", defaults.max_consecutive_defects)
            ),
        )


class InspectionScheduler:
    """巡检任务队列。线程模型：单线程调用（与 pipeline 一致）。"""

    def __init__(self, config: SchedulerConfig | None = None, gridmap: GridMap | None = None):
        self.cfg = config or SchedulerConfig()
        self.raw_map = gridmap
        self.map = gridmap
        self._defect_tasks: deque[TaskPoint] = deque()
        self._inspection_tasks: deque[TaskPoint] = deque()
        # id(任务点) -> 缺陷点世界坐标：判重看缺陷本身，不看机位
        self._claims: dict[int, tuple[float, float]] = {}
        # id(任务点) -> 当前对数几率信念 L（用于接近途中负观测主动核销幽灵任务）
        self._task_beliefs: dict[int, float] = {}
        self._cancelled_buffer: list[TaskPoint] = []
        self._visited: list[tuple[float, float]] = []
        # 已核销幽灵点的空间隔离冷却：[(x, y, expire_frame_id)]，防止同位置反光簇刚销单又立刻重建
        self._quarantine: list[tuple[float, float, int]] = []
        # 候选缺陷点：{键: {"xy": (x, y), "frames": set(frame_id), "belief": float, "last_frame": int}}
        self._candidates: dict[int, dict] = {}
        self._next_cand_id: int = 1
        self._consecutive_defects: int = 0
        self.stats: dict[str, int] = {
            "events": 0,
            "defect_detections": 0,
            "tasks_created": 0,
            "tasks_cancelled": 0,
            "candidates_expired": 0,
            "duplicates_skipped": 0,
            "no_feasible_pose": 0,
            "pending_confirm": 0,
        }

    # ------------------------------------------------------------------ 队列
    def set_map(self, gridmap: GridMap | None) -> None:
        self.map = gridmap
        if self.raw_map is None and gridmap is not None:
            self.raw_map = gridmap

    @property
    def queue_size(self) -> int:
        return len(self._defect_tasks) + len(self._inspection_tasks)

    def pending(self) -> list[TaskPoint]:
        if self._should_yield_to_inspection():
            return list(self._inspection_tasks) + list(self._defect_tasks)
        return list(self._defect_tasks) + list(self._inspection_tasks)

    def _should_yield_to_inspection(self) -> bool:
        quota = int(self.cfg.max_consecutive_defects)
        return (
            quota > 0
            and self._consecutive_defects >= quota
            and bool(self._inspection_tasks)
        )

    def next_task(self) -> TaskPoint | None:
        if self._should_yield_to_inspection():
            return self._inspection_tasks[0]
        if self._defect_tasks:
            return self._defect_tasks[0]
        if self._inspection_tasks:
            return self._inspection_tasks[0]
        return None

    def pop_task(self) -> TaskPoint | None:
        if self._should_yield_to_inspection():
            return self._inspection_tasks.popleft()
        if self._defect_tasks:
            return self._defect_tasks.popleft()
        if self._inspection_tasks:
            return self._inspection_tasks.popleft()
        return None

    def pop_cancelled(self) -> list[TaskPoint]:
        """取出并清空最近由负观测核销的幽灵任务列表（供 pipeline 记台账）。"""
        out = list(self._cancelled_buffer)
        self._cancelled_buffer.clear()
        return out

    def complete(self, task: TaskPoint | None) -> bool:
        """把任务标记为完成（从队列里移除）。"""
        if task is None:
            return False
        claim = self._claims.pop(id(task), None)
        self._task_beliefs.pop(id(task), None)
        if claim is not None and claim not in self._visited:
            self._visited.append(claim)
        for queue in (self._defect_tasks, self._inspection_tasks):
            for i, item in enumerate(queue):
                if _same_task(item, task):
                    del queue[i]
                    if task.reason == "defect_revisit":
                        self._consecutive_defects += 1
                    else:
                        self._consecutive_defects = 0
                    return True
        return False

    def add_inspection_point(self, point: TaskPoint | Sequence[float]) -> TaskPoint:
        task = point if isinstance(point, TaskPoint) else TaskPoint(float(point[0]), float(point[1]), 0.0, "inspection")
        if len(self._inspection_tasks) < self.cfg.max_queue:
            self._inspection_tasks.append(task)
        return task

    def add_inspection_points(self, points: Iterable[Sequence[float]]) -> list[TaskPoint]:
        return [self.add_inspection_point(p) for p in points]

    def clear(self) -> None:
        self._defect_tasks.clear()
        self._inspection_tasks.clear()
        self._claims.clear()
        self._task_beliefs.clear()
        self._cancelled_buffer.clear()
        self._quarantine.clear()
        self._candidates.clear()
        self._consecutive_defects = 0
        # _visited 保留：已复检过的缺陷不该因为清队列又被重新排队

    def reset(self) -> None:
        """整段实验复位：队列、claim、已复检记录、统计全部归零。

        与 ``clear()`` 的区别：``clear()`` 保留 ``_visited``，避免同一个缺陷
        在一次巡检中被反复派单；``reset()`` 用于同一个 pipeline 对象反复
        ``run()`` 复现实验。
        """
        self._defect_tasks.clear()
        self._inspection_tasks.clear()
        self._claims.clear()
        self._task_beliefs.clear()
        self._cancelled_buffer.clear()
        self._quarantine.clear()
        self._candidates.clear()
        self._visited.clear()
        self._consecutive_defects = 0
        for key in self.stats:
            self.stats[key] = 0

    # ------------------------------------------------------------------ 缺陷事件
    def submit(
        self,
        event: DetectionEvent,
        current_pose: Sequence[float] | None = None,
        is_in_fov: Callable[[float, float], bool] | None = None,
    ) -> list[TaskPoint]:
        """处理一帧事件，返回本次新建的复检任务点。"""
        self.stats["events"] += 1
        fid = int(event.frame_id)
        self._prune_expired_candidates(fid)

        created: list[TaskPoint] = []
        observed_points: list[tuple[float, float]] = []

        for det in event.defect_detections(self.cfg.defect_confidence):
            self.stats["defect_detections"] += 1
            if det.world_xy is None:
                continue
            xy = (float(det.world_xy[0]), float(det.world_xy[1]))
            observed_points.append(xy)

            # 若命中已在队列里的待复检任务，强化其信念后跳过重复建单
            matched_tid = self._find_active_claim(xy)
            if matched_tid is not None:
                if self.cfg.use_belief and matched_tid in self._task_beliefs:
                    self._task_beliefs[matched_tid] = min(
                        float(self.cfg.belief_max),
                        self._task_beliefs[matched_tid] + self._hit_delta(det.confidence),
                    )
                self.stats["duplicates_skipped"] += 1
                continue
            if self._is_visited(xy) or self._is_quarantined(xy, fid):
                self.stats["duplicates_skipped"] += 1
                continue

            confirmed_xy, confirmed_belief = self._confirm(xy, fid, det.confidence)
            if confirmed_xy is None:
                self.stats["pending_confirm"] += 1
                continue
            pose = self.plan_revisit_pose(confirmed_xy, current_pose)
            if pose is None:
                self.stats["no_feasible_pose"] += 1
                continue
            task = TaskPoint(pose[0], pose[1], pose[2], "defect_revisit")
            if len(self._defect_tasks) < self.cfg.max_queue:
                self._defect_tasks.append(task)
                self._claims[id(task)] = confirmed_xy
                self._task_beliefs[id(task)] = min(float(self.cfg.belief_max), confirmed_belief)
                created.append(task)
                self.stats["tasks_created"] += 1

        if self.cfg.use_belief and current_pose is not None and is_in_fov is not None:
            self._apply_negative_observations(current_pose, is_in_fov, observed_points, fid)

        return created

    def _hit_delta(self, confidence: float) -> float:
        # 置信度越高，正观测对数几率增益略大（保持在 [0.75, 1.25] * belief_hit 区间）
        scale = 0.5 + 0.75 * max(0.0, min(1.0, float(confidence)))
        return float(self.cfg.belief_hit) * scale

    def _prune_expired_candidates(self, frame_id: int) -> None:
        win = int(self.cfg.confirm_window)
        if win <= 0 or not self._candidates:
            return
        cutoff = frame_id - win
        stale_keys: list[int] = []
        for cid, item in self._candidates.items():
            item["frames"] = {f for f in item["frames"] if f >= cutoff}
            if not item["frames"] and int(item.get("last_frame", frame_id)) < cutoff:
                stale_keys.append(cid)
        for cid in stale_keys:
            self._candidates.pop(cid, None)
            self.stats["candidates_expired"] += 1

    def _confirm(
        self,
        xy: tuple[float, float],
        frame_id: int,
        confidence: float = 0.9,
    ) -> tuple[tuple[float, float] | None, float]:
        """滑动窗口 K 帧确认 + 可选 Log-Odds 信念门限。

        返回 ``(confirmed_xy, belief)``；未达确认条件时 ``confirmed_xy`` 为 ``None``。
        """
        k = max(1, int(self.cfg.confirm_frames))
        use_belief = bool(self.cfg.use_belief)
        if k <= 1 and not use_belief:
            return xy, float(self.cfg.belief_max)

        x, y = xy
        radius = self.cfg.confirm_radius
        if radius <= 0.0:
            radius = max(self.cfg.dedupe_radius, 0.05)
        best_cid, best_dist = None, math.inf
        for cid, item in self._candidates.items():
            cx, cy = item["xy"]
            d = math.hypot(cx - x, cy - y)
            if d <= radius and d < best_dist:
                best_cid, best_dist = cid, d

        delta = self._hit_delta(confidence)
        if best_cid is None:
            cid = self._next_cand_id
            self._next_cand_id += 1
            item = {
                "xy": (x, y),
                "n": 1,
                "frames": {frame_id},
                "belief": min(float(self.cfg.belief_max), delta),
                "last_frame": frame_id,
            }
            self._candidates[cid] = item
            best_cid = cid
        else:
            item = self._candidates[best_cid]
            if frame_id not in item["frames"]:
                n = int(item.get("n", 1)) + 1
                cx, cy = item["xy"]
                # 在线均值平滑多帧投影坐标抖动
                item["xy"] = ((cx * (n - 1) + x) / n, (cy * (n - 1) + y) / n)
                item["n"] = n
                item["frames"].add(frame_id)
                item["belief"] = min(float(self.cfg.belief_max), float(item["belief"]) + delta)
            item["last_frame"] = frame_id

        enough_frames = len(item["frames"]) >= k
        enough_belief = (not use_belief) or (float(item["belief"]) >= float(self.cfg.belief_spawn))
        if enough_frames and enough_belief:
            popped = self._candidates.pop(best_cid)
            return popped["xy"], float(popped["belief"])
        return None, float(item["belief"])

    def _point_unobstructed_in_fov(
        self,
        xy: tuple[float, float],
        current_pose: Sequence[float],
        is_in_fov: Callable[[float, float], bool],
    ) -> bool:
        if not is_in_fov(xy[0], xy[1]):
            return False
        los_map = self.raw_map if self.raw_map is not None else self.map
        if los_map is None:
            return True
        return bool(
            los_map.line_clear_world(
                (float(current_pose[0]), float(current_pose[1])),
                xy,
                step=los_map.resolution,
            )
        )

    def _apply_negative_observations(
        self,
        current_pose: Sequence[float],
        is_in_fov: Callable[[float, float], bool],
        observed_points: list[tuple[float, float]],
        frame_id: int = 0,
    ) -> None:
        """对处于无遮挡相机视锥内但本帧未检出的候选点与待复检点施加负观测衰减。"""
        radius = max(float(self.cfg.dedupe_radius), 0.05)
        miss = float(self.cfg.belief_miss)
        cancel_th = float(self.cfg.belief_cancel)

        def _was_seen(pt: tuple[float, float]) -> bool:
            return any(math.hypot(pt[0] - ox, pt[1] - oy) <= radius for ox, oy in observed_points)

        # 1) 候选池中的点：视锥内未见则扣减信念，跌破门限直接淘汰
        drop_cids: list[int] = []
        for cid, item in self._candidates.items():
            pt = item["xy"]
            if _was_seen(pt):
                continue
            if self._point_unobstructed_in_fov(pt, current_pose, is_in_fov):
                item["belief"] = float(item["belief"]) - miss
                if item["belief"] <= cancel_th:
                    drop_cids.append(cid)
        for cid in drop_cids:
            self._candidates.pop(cid, None)
            self.stats["candidates_expired"] += 1

        # 2) 已入队的待复检任务：接近途中若目标点已在无遮挡视锥内却持续空无一物，主动核销幽灵单
        to_cancel: list[TaskPoint] = []
        for task in list(self._defect_tasks):
            tid = id(task)
            claim = self._claims.get(tid)
            if claim is None or _was_seen(claim):
                continue
            if self._point_unobstructed_in_fov(claim, current_pose, is_in_fov):
                new_b = self._task_beliefs.get(tid, float(self.cfg.belief_spawn)) - miss
                self._task_beliefs[tid] = new_b
                if new_b <= cancel_th:
                    to_cancel.append(task)

        for task in to_cancel:
            tid = id(task)
            claim = self._claims.pop(tid, None)
            self._task_beliefs.pop(tid, None)
            try:
                self._defect_tasks.remove(task)
            except ValueError:
                continue
            if claim is not None and int(self.cfg.quarantine_frames) > 0:
                self._quarantine.append(
                    (claim[0], claim[1], int(frame_id) + int(self.cfg.quarantine_frames))
                )
            self._cancelled_buffer.append(task)
            self.stats["tasks_cancelled"] += 1

    def _is_quarantined(self, xy: tuple[float, float], frame_id: int) -> bool:
        if not self._quarantine:
            return False
        self._quarantine = [q for q in self._quarantine if q[2] > frame_id]
        r = self.cfg.dedupe_radius
        x, y = xy
        return any(math.hypot(qx - x, qy - y) <= r for qx, qy, _ in self._quarantine)

    def _find_active_claim(self, xy: tuple[float, float]) -> int | None:
        r = self.cfg.dedupe_radius
        x, y = xy
        for tid, (cx, cy) in self._claims.items():
            if math.hypot(cx - x, cy - y) <= r:
                return tid
        return None

    def _is_visited(self, xy: tuple[float, float]) -> bool:
        r = self.cfg.dedupe_radius
        x, y = xy
        for cx, cy in self._visited:
            if math.hypot(cx - x, cy - y) <= r:
                return True
        return False

    def _is_duplicate(self, xy: Sequence[float]) -> bool:
        pt = (float(xy[0]), float(xy[1]))
        return self._find_active_claim(pt) is not None or self._is_visited(pt)

    # ------------------------------------------------------------------ 机位生成
    def plan_revisit_pose(
        self,
        defect_xy: Sequence[float],
        current_pose: Sequence[float] | None = None,
    ) -> tuple[float, float, float] | None:
        """围着缺陷点找可观测机位，返回 ``(x, y, yaw)``；找不到返回 None。"""
        dx, dy = float(defect_xy[0]), float(defect_xy[1])
        current = (0.0, 0.0) if current_pose is None else (float(current_pose[0]), float(current_pose[1]))
        ranges = [self.cfg.revisit_range,
                  self.cfg.revisit_range * 0.75,
                  self.cfg.revisit_range * 0.5,
                  self.cfg.revisit_range * 1.25]
        best: tuple[float, float, float, float] | None = None
        for r in ranges:
            for i in range(max(4, self.cfg.view_angles)):
                ang = 2.0 * math.pi * i / max(4, self.cfg.view_angles)
                cx = dx + r * math.cos(ang)
                cy = dy + r * math.sin(ang)
                if not self._pose_usable(cx, cy, dx, dy):
                    continue
                score = math.hypot(cx - current[0], cy - current[1])
                if best is None or score < best[0]:
                    best = (score, cx, cy, ang)
            if best is not None:
                break
        if best is None:
            return None
        _, x, y, _ = best
        yaw = math.atan2(dy - y, dx - x)
        return (x, y, yaw)

    def _pose_usable(self, x: float, y: float, dx: float, dy: float) -> bool:
        if self.map is None:
            return True
        if not self.map.is_free_world(x, y):
            return False
        # 机位本身需满足膨胀可通行，而视线遮挡按原始实体障碍判定
        los_map = self.raw_map if self.raw_map is not None else self.map
        mid_x, mid_y = (x + dx) / 2.0, (y + dy) / 2.0
        if not los_map.is_free_world(mid_x, mid_y):
            return False
        return los_map.line_clear_world((x, y), (dx, dy), step=los_map.resolution * 1.0)


def _same_task(a: TaskPoint, b: TaskPoint, tol: float = 1e-6) -> bool:
    return (a.reason == b.reason
            and abs(a.x - b.x) <= tol and abs(a.y - b.y) <= tol)
