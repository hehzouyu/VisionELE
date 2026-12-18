"""端到端联动（D5）：图像帧 → 检测事件 → 任务点 → 导航 → 台账。

一次循环（``tick``）
--------------------
1. 取当前任务点（缺陷复检优先），必要时重置规划目标；
2. 执行一个控制周期：A*+DWA → ``VelocityCommand`` → 仿真车体积分；
3. 用当前位置「拍」一帧 → 检测器 → 像素框 → 地面投影填 ``world_xy``；
4. ``DetectionEvent`` 交调度器（可能生成新的复检任务）；
5. 到点则完成任务，检测事件与任务流转写 ``defect_ledger.jsonl``。

时延预算：检测 < 200 ms + 决策 < 30 ms → 单循环 < 500 ms（``latency()`` 会给出实测）。
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable, Sequence

from ..decision.dwa import DWAConfig
from ..decision.astar import AStarConfig
from ..decision.map import GridMap
from ..decision.planner import Planner, PlannerConfig
from ..decision.scheduler import InspectionScheduler, SchedulerConfig
from ..utils.config import cfg_get, resolve_path
from ..utils.io import append_jsonl, date_tag, ensure_dir, iso_now, new_id, percentile, save_json
from ..utils.logger import get_logger
from .coords import CameraModel, fill_world_xy, world_to_pixel
from .detection_cache import CacheReplay
from .schema import Detection, DetectionEvent, TaskPoint, VelocityCommand
from .triangulation import DefectTriangulator, TriangulationConfig

if TYPE_CHECKING:
    from .visual_tracking import VisualTracker


@dataclass(eq=False)
class Frame:
    """一帧相机数据（仿真里 image 可以是 None）。"""

    frame_id: int = 0
    image: Any = None
    pose: tuple[float, float, float] = (0.0, 0.0, 0.0)
    timestamp: str = field(default_factory=iso_now)
    timestamp_s: float | None = None


@dataclass(eq=False)
class SimRobot:
    """单差速运动学积分（仿真阶段代替实机）。"""

    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0

    @property
    def pose(self) -> tuple[float, float, float]:
        return (self.x, self.y, self.yaw)

    def apply(self, command: VelocityCommand, dt: float) -> tuple[float, float, float]:
        if command.stop:
            return self.pose
        self.yaw = _wrap(self.yaw + command.angular * dt)
        self.x += command.linear * dt * math.cos(self.yaw)
        self.y += command.linear * dt * math.sin(self.yaw)
        return self.pose


@dataclass(eq=False)
class StepRecord:
    step: int
    pose: tuple[float, float, float]
    command: VelocityCommand
    task: TaskPoint | None
    path: list[tuple[float, float]]
    event: DetectionEvent | None
    created_tasks: list[TaskPoint] = field(default_factory=list)
    completed_task: TaskPoint | None = None
    detect_ms: float = 0.0
    decision_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "pose": list(self.pose),
            "command": self.command.to_dict(),
            "task": None if self.task is None else self.task.to_dict(),
            "path": [list(p) for p in self.path],
            "event": None if self.event is None else self.event.to_dict(),
            "created_tasks": [t.to_dict() for t in self.created_tasks],
            "completed_task": None if self.completed_task is None else self.completed_task.to_dict(),
            "detect_ms": self.detect_ms,
            "decision_ms": self.decision_ms,
        }


def _wrap(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


_DEFAULT_LEDGER: Any = object()


class InspectionPipeline:
    """把视觉事件与决策导航缝在一起的最小可运行闭环。"""

    def __init__(
        self,
        gridmap: GridMap,
        planner: Planner | None = None,
        scheduler: InspectionScheduler | None = None,
        detector: Callable[[Frame], list[Detection]] | None = None,
        camera: CameraModel | None = None,
        robot: SimRobot | None = None,
        dt: float = 0.1,
        max_steps: int = 3000,
        goal_tolerance: float = 0.15,
        ledger_path: str | Path | None = None,
        logger=None,
        inspect_points: Iterable[Sequence[float]] | None = None,
        triangulator: DefectTriangulator | None = None,
        visual_tracker: VisualTracker | None = None,
        replay: CacheReplay | None = None,
    ):
        if detector is not None and replay is not None:
            raise ValueError("configure either a detector or a cache replay")
        self.map = gridmap
        self.planner = planner or Planner(gridmap)
        self.scheduler = scheduler or InspectionScheduler(
            gridmap=gridmap, stream_id=replay.stream_id if replay is not None else None,
        )
        if self.scheduler.cfg.policy != "fifo":
            self.scheduler.set_map(self.planner.planning_map)
            self.scheduler.set_route_estimator(self.planner.estimate_route_length, self.planner.dwa_cfg.v_max)
        self._lifecycle_log_cursor = 0
        self._dispatch_log_cursor = 0
        self._dwell_task: str | None = None
        self._dwell_elapsed = 0.0
        # 预设巡检点：reset() 时重新入队，保证复位后还能从头复现整条链路
        self.inspect_points: list[tuple[float, float]] = [
            (float(p[0]), float(p[1])) for p in (inspect_points or [])
        ]
        if self.inspect_points:
            self.scheduler.add_inspection_points(self.inspect_points)
        self.detector = detector
        self.replay = replay
        self.camera = camera or CameraModel()
        self.triangulator = triangulator
        self.visual_tracker = visual_tracker
        self.robot = robot or SimRobot()
        self.start_pose: tuple[float, float, float] = tuple(self.robot.pose)  # type: ignore[assignment]
        self.dt = float(dt)
        self.max_steps = int(max_steps)
        self.goal_tolerance = float(goal_tolerance)
        self.ledger_path = Path(ledger_path) if ledger_path else None
        self.log = logger or get_logger("pipeline")

        self.step_index = 0
        self.events: list[DetectionEvent] = []
        self.records: list[StepRecord] = []
        self.completed: list[TaskPoint] = []
        self.latencies: dict[str, list[float]] = {"detect_ms": [], "decision_ms": [], "cycle_ms": []}

    # ------------------------------------------------------------------ 构建
    @classmethod
    def build(
        cls,
        decision_cfg: dict,
        pipeline_cfg: dict,
        gridmap: GridMap,
        detector: Callable[[Frame], list[Detection]] | None = None,
        start_pose: Sequence[float] = (0.0, 0.0, 0.0),
        inspect_points: Iterable[Sequence[float]] | None = None,
        ledger_path: str | Path | None = _DEFAULT_LEDGER,
        logger=None,
        replay: CacheReplay | None = None,
    ) -> "InspectionPipeline":
        map_cfg = decision_cfg.get("map", {}) or {}
        robot_radius = float(map_cfg.get("robot_radius", 0.3))
        planner = Planner(
            gridmap,
            astar_cfg=AStarConfig.from_dict(decision_cfg.get("astar")),
            dwa_cfg=DWAConfig.from_dict(decision_cfg.get("dwa"), robot_radius=robot_radius),
            planner_cfg=PlannerConfig.from_dict(decision_cfg.get("planner")),
        )
        scheduler = InspectionScheduler(
            SchedulerConfig.from_dict(decision_cfg.get("scheduler")), gridmap,
            stream_id=replay.stream_id if replay is not None else None,
        )
        # 复检机位与全局规划器共用同一张膨胀地图（robot_radius + safety_margin），避免机位落入规划禁区
        scheduler.set_map(planner.planning_map)

        if ledger_path is _DEFAULT_LEDGER:
            results_root = resolve_path(cfg_get(pipeline_cfg, "paths.results_root", "../results"))
            ledger_path = ensure_dir(results_root / "logs") / f"defect_ledger_{date_tag()}.jsonl"

        camera = CameraModel.from_dict(pipeline_cfg.get("camera"))
        triangulation_cfg = TriangulationConfig.from_dict(pipeline_cfg.get("triangulation"))
        tracking = dict(pipeline_cfg.get("visual_tracking") or {})
        visual_tracker = None
        if tracking.pop("enabled", False):
            from .visual_tracking import TrackingConfig, VisualTracker
            visual_tracker = VisualTracker(TrackingConfig(**tracking))
        return cls(
            gridmap=gridmap,
            planner=planner,
            scheduler=scheduler,
            detector=detector,
            camera=camera,
            robot=SimRobot(float(start_pose[0]), float(start_pose[1]), float(start_pose[2])),
            dt=float(cfg_get(pipeline_cfg, "pipeline.dt", 0.1)),
            max_steps=int(cfg_get(pipeline_cfg, "pipeline.max_steps", 3000)),
            goal_tolerance=planner.cfg.goal_tolerance,
            ledger_path=ledger_path,
            logger=logger,
            inspect_points=inspect_points,
            triangulator=DefectTriangulator(camera, triangulation_cfg) if triangulation_cfg.enabled else None,
            visual_tracker=visual_tracker,
            replay=replay,
        )

    # ------------------------------------------------------------------ 单步
    def make_frame(self, frame_id: int | None = None) -> Frame:
        return Frame(
            frame_id=self.step_index if frame_id is None else int(frame_id),
            image=None,
            pose=self.robot.pose,
            timestamp=iso_now(),
            timestamp_s=(self.step_index * self.dt if self.scheduler.lifecycle is not None else None),
        )

    def detect(self, frame: Frame) -> list[Detection]:
        if self.replay is not None:
            return self.replay.read(frame.frame_id).event.detections
        if self.detector is None:
            return []
        return list(self.detector(frame))

    def _point_in_fov(self, pose: Sequence[float], x: float, y: float) -> bool:
        """判断任务定位是否落在当前相机视锥内，留 8px 边缘余量。"""
        max_r = float(getattr(self.detector, "max_range_m", 6.0))
        dx, dy = float(x) - float(pose[0]), float(y) - float(pose[1])
        dist = math.hypot(dx, dy)
        if dist > max_r or dist < 1e-6:
            return False
        height = 0.0
        if self.triangulator is not None:
            height = self.triangulator.height_near(x, y, self.scheduler.cfg.dedupe_radius)
            if height is None:
                return False
        u, v, visible = world_to_pixel(self.camera, pose, x, y, height)
        if not visible:
            return False
        margin = 8.0
        return (margin <= u < self.camera.width - margin) and (
            margin <= v < self.camera.height - margin
        )

    def process(self, frame: Frame) -> tuple[DetectionEvent, list[TaskPoint]]:
        if self.replay is None:
            event = DetectionEvent(frame_id=frame.frame_id, timestamp=frame.timestamp,
                                   detections=self.detect(frame), timestamp_s=frame.timestamp_s)
            if self.scheduler.lifecycle is not None:
                event.event_id = f"{self.scheduler.lifecycle.stream_id}:frame:{frame.frame_id}"
            observation_pose = frame.pose
            station = None
        else:
            cached = self.replay.read(frame.frame_id)
            event = cached.event
            observation_pose = cached.pose
            station = cached.observation_station
        if self.visual_tracker is not None:
            if self.replay is None or frame.image is not None:
                event.detections = [replace(det, visual_track_id=None) for det in event.detections]
                self.visual_tracker.update(frame.frame_id, frame.image, event.detections)
            else:
                self.visual_tracker.update(frame.frame_id, None, [])
        if observation_pose is not None:
            if event.detections:
                fill_world_xy(event, self.camera, observation_pose, project_defects=self.triangulator is None)
            if self.triangulator is not None:
                self.triangulator.update(event, observation_pose, self.scheduler.cfg.defect_confidence)

        def visible(x: float, y: float) -> bool:
            return observation_pose is not None and self._point_in_fov(observation_pose, x, y)

        created = self.scheduler.submit(
            event,
            current_pose=observation_pose,
            is_in_fov=visible if observation_pose is not None else None,
            observation_station=station,
        )
        cancelled = self.scheduler.pop_cancelled()
        if event.detections:
            self.events.append(event)
            self._ledger({
                "type": "detection_event",
                "event": event.to_dict(),
                "pose": list(observation_pose) if observation_pose is not None else None,
                **({"observation_station": station} if station is not None else {}),
            })
            for task in created:
                self._ledger({"type": "task_created", "event_id": event.event_id, "task": task.to_dict()})
        for ctask in cancelled:
            self._ledger({"type": "task_cancelled", "frame_id": frame.frame_id, "task": ctask.to_dict()})
        self._flush_lifecycle_log()
        return event, created

    def tick(self, frame: Frame | None = None) -> StepRecord:
        self.step_index += 1
        cycle_t0 = time.perf_counter()

        routed = self.scheduler.cfg.policy != "fifo"
        t0 = time.perf_counter()
        task = self.scheduler.next_task(self.robot.pose) if routed else self.scheduler.next_task()
        if task is not None:
            self.scheduler.start_task(task)
            self.planner.set_goal(task)
        elif routed and self.planner.goal is not None:
            self.planner.clear_goal()

        if not routed:
            t0 = time.perf_counter()
        command = self.planner.step(self.robot.pose, self.dt)
        decision_ms = (time.perf_counter() - t0) * 1000.0
        self.robot.apply(command, self.dt)

        frame = frame or self.make_frame()
        t1 = time.perf_counter()
        event, created = self.process(frame)
        detect_ms = (time.perf_counter() - t1) * 1000.0

        completed: TaskPoint | None = None
        if task is not None:
            if task not in self.scheduler.pending():
                # 当前目标任务已被负观测主动核销，立即清空规划器目标切换下一任务
                self.planner.clear_goal()
            else:
                dist = math.hypot(task.x - self.robot.x, task.y - self.robot.y)
                reached = self.planner.arrived or dist <= self.goal_tolerance
                if not reached and self._dwell_task == task.task_id:
                    self._dwell_elapsed = 0.0
                if reached and self._observation_finished(task, command):
                    if self.scheduler.complete(task):
                        completed = task
                        self.completed.append(task)
                        self.planner.clear_goal()
                        self._ledger({"type": "task_completed", "task": task.to_dict()})
        self._flush_lifecycle_log()
        self._flush_dispatch_log()

        record = StepRecord(
            step=self.step_index,
            pose=self.robot.pose,
            command=command,
            task=task,
            path=list(self.planner.path or []),
            event=event,
            created_tasks=created,
            completed_task=completed,
            detect_ms=detect_ms,
            decision_ms=decision_ms,
        )
        self.records.append(record)
        self.latencies["detect_ms"].append(detect_ms)
        self.latencies["decision_ms"].append(decision_ms)
        self.latencies["cycle_ms"].append((time.perf_counter() - cycle_t0) * 1000.0)
        return record

    # ------------------------------------------------------------------ 整段
    def run(
        self,
        max_steps: int | None = None,
        on_step: Callable[[StepRecord], None] | None = None,
    ) -> dict[str, Any]:
        limit = int(max_steps or self.max_steps)
        t_start = time.perf_counter()
        idle_ticks = 0
        while self.step_index < limit:
            record = self.tick()
            if on_step is not None:
                on_step(record)
            if self.scheduler.cfg.policy == "fifo":
                done = self.scheduler.next_task() is None and self.planner.goal is None
            else:
                done = record.task is None and not record.created_tasks and self.planner.goal is None
            idle_ticks = idle_ticks + 1 if done else 0
            if idle_ticks >= 3:      # 连续几拍都没有任务，收工
                break
        if self.step_index >= limit and self.scheduler.lifecycle is not None:
            self.scheduler.timeout_pending_tasks("simulation_step_budget_reached")
            self._flush_lifecycle_log()
        return self.summary(duration_s=time.perf_counter() - t_start)

    # ------------------------------------------------------------------ 统计
    def latency(self) -> dict[str, dict[str, float]]:
        return {
            key: {
                "mean": float(sum(vals) / len(vals)) if vals else float("nan"),
                "p50": percentile(vals, 50),
                "p95": percentile(vals, 95),
                "max": max(vals) if vals else float("nan"),
                "n": len(vals),
            }
            for key, vals in self.latencies.items()
        }

    def summary(self, duration_s: float | None = None) -> dict[str, Any]:
        clearance: list[float] = []
        for rec in self.records:
            try:
                clearance.append(float(self.map.nearest_obstacle_distance(rec.pose[0], rec.pose[1])))
            except Exception:  # pragma: no cover - 地图接口不支持时跳过
                break
        radius = float(getattr(getattr(getattr(self.planner, "dwa", None), "cfg", None), "robot_radius", 0.3))
        return {
            "steps": self.step_index,
            "events": len(self.events),
            "defect_events": sum(1 for e in self.events if e.has_defect),
            "tasks_completed": len(self.completed),
            "completed_tasks": [t.to_dict() for t in self.completed],
            "tasks_pending": self.scheduler.queue_size,
            "replans": self.planner.replans,
            "scheduler_stats": dict(self.scheduler.stats),
            "latency": self.latency(),
            "duration_s": duration_s,
            "final_pose": list(self.robot.pose),
            "min_clearance_m": min(clearance) if clearance else None,
            "collisions": sum(1 for d in clearance if d < radius),
            "ledger": None if self.ledger_path is None else str(self.ledger_path),
        }

    def save_summary(self, path: str | Path) -> Path:
        return save_json(self.summary(), path)

    # ------------------------------------------------------------------ 内部
    def _observation_finished(self, task: TaskPoint, command: VelocityCommand) -> bool:
        if self.scheduler.cfg.policy == "fifo" or task.reason != "defect_revisit":
            return True
        duration = self.scheduler.cfg.utility.observation_duration
        if duration == 0:
            return True
        if self._dwell_task != task.task_id:
            self._dwell_task = task.task_id
            self._dwell_elapsed = 0.0
        if not command.is_moving:
            self._dwell_elapsed += self.dt
        else:
            self._dwell_elapsed = 0.0
        return self._dwell_elapsed + 1e-9 >= duration

    def _flush_dispatch_log(self) -> None:
        for row in self.scheduler.decision_log[self._dispatch_log_cursor:]:
            self._ledger({"type": "revisit_dispatch", **row})
            self._dispatch_log_cursor += 1

    def _flush_lifecycle_log(self) -> None:
        lifecycle = self.scheduler.lifecycle
        if lifecycle is None:
            return
        for row in lifecycle.log[self._lifecycle_log_cursor:]:
            self._ledger({"type": "target_lifecycle", **row})
            self._lifecycle_log_cursor += 1

    def _ledger(self, record: dict[str, Any]) -> None:
        if self.ledger_path is None:
            return
        record = {"timestamp": iso_now(), **record}
        append_jsonl(record, self.ledger_path)

    def reset(self) -> None:
        self.step_index = 0
        self.events.clear()
        self.records.clear()
        self.completed.clear()
        for key in self.latencies:
            self.latencies[key].clear()
        # 位姿也回到起点：同一个 pipeline 对象可以反复 run() 复现同一段实验
        self.robot.x, self.robot.y, self.robot.yaw = self.start_pose
        self.planner.reset()
        self.scheduler.reset()
        self._lifecycle_log_cursor = 0
        self._dispatch_log_cursor = 0
        self._dwell_task = None
        self._dwell_elapsed = 0.0
        if self.visual_tracker is not None:
            self.visual_tracker.reset()
        if self.triangulator is not None:
            self.triangulator.reset()
        reset_detector = getattr(self.detector, "reset", None)
        if callable(reset_detector):
            reset_detector()
        if self.inspect_points:
            self.scheduler.add_inspection_points(self.inspect_points)
