"""全项目共用的数据结构（口径固定，改动需同步本文档与三个 config）。

口径
----
- ``class_id``：0=normal 1=flashover 2=broken（全文一致，不再加别的类别）
- ``bbox``：像素坐标 ``(x1, y1, x2, y2)``，左上原点
- ``world_xy``：地图世界坐标（米），由 ``coords.py`` 填写
- ``VelocityCommand``：标准「线速度 + 角速度」指令，ROS2 / 串口都能接

所有结构都能 ``to_dict()`` / ``from_dict()`` / ``to_json()`` / ``from_json()``，
往返不丢字段（测试里断言过）。
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Sequence

from ..utils.io import iso_now, new_id

CLASS_NAMES: dict[int, str] = {0: "normal", 1: "flashover", 2: "broken"}
DEFECT_CLASS_IDS: frozenset[int] = frozenset({1, 2})

BBox = tuple[float, float, float, float]


def _as_bbox(value: Sequence[float]) -> BBox:
    if len(value) != 4:
        raise ValueError(f"bbox 必须是 4 个数，收到 {len(value)} 个")
    x1, y1, x2, y2 = (float(v) for v in value)
    return (x1, y1, x2, y2)


@dataclass(eq=True)
class Detection:
    """单个检测框。"""

    class_id: int
    confidence: float
    bbox: BBox
    world_xy: tuple[float, float] | None = None
    world_xyz: tuple[float, float, float] | None = None
    visual_track_id: str | None = None
    class_scores: dict[int, float] | None = None
    logits: dict[int, float] | None = None
    calibrated_probability: float | None = None
    calibration_id: str | None = None
    calibration_method: str | None = None
    evidence_source: str = "raw_confidence"
    calibration_dataset: str | None = None
    calibrator_hash: str | None = None

    def __post_init__(self) -> None:
        self.class_id = int(self.class_id)
        if self.class_id not in CLASS_NAMES:
            raise ValueError(f"非法 class_id={self.class_id}，只允许 {sorted(CLASS_NAMES)}")
        self.confidence = float(self.confidence)
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence 必须在 [0, 1]，收到 {self.confidence}")
        provenance = (self.calibration_id, self.calibration_method,
                      self.calibration_dataset, self.calibrator_hash)
        if self.calibrated_probability is None:
            if any(value is not None for value in provenance) or self.evidence_source != "raw_confidence":
                raise ValueError("calibration metadata requires a calibrated probability")
        elif (not 0 <= self.calibrated_probability <= 1
              or self.evidence_source != "calibrated_probability"
              or not all(isinstance(value, str) and value for value in provenance)):
            raise ValueError("a calibrated probability requires complete calibration provenance")
        self.bbox = _as_bbox(self.bbox)
        if self.bbox[2] < self.bbox[0] or self.bbox[3] < self.bbox[1]:
            raise ValueError(f"bbox 需要 x2>=x1 且 y2>=y1，收到 {self.bbox}")
        if self.world_xy is not None:
            self.world_xy = (float(self.world_xy[0]), float(self.world_xy[1]))
        if self.world_xyz is not None:
            x, y, z = self.world_xyz
            self.world_xyz = (float(x), float(y), float(z))
            self.world_xy = self.world_xyz[:2]
        for field_name in ("class_scores", "logits"):
            values = getattr(self, field_name)
            if values is not None:
                scores = {int(key): float(value) for key, value in values.items()}
                if not scores or not all(
                    key in CLASS_NAMES and math.isfinite(value)
                    and (field_name == "logits" or 0 <= value <= 1)
                    for key, value in scores.items()
                ):
                    raise ValueError(f"非法 {field_name}")
                setattr(self, field_name, scores)

    @property
    def raw_confidence(self) -> float:
        return self.confidence

    # -- 便捷属性 ---------------------------------------------------------
    @property
    def class_name(self) -> str:
        return CLASS_NAMES[self.class_id]

    @property
    def is_defect(self) -> bool:
        return self.class_id in DEFECT_CLASS_IDS

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.bbox
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)

    # -- 序列化 -----------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        data = {
            "class_id": self.class_id,
            "confidence": self.confidence,
            "raw_confidence": self.raw_confidence,
            "evidence_source": self.evidence_source,
            "bbox": list(self.bbox),
            "world_xy": list(self.world_xy) if self.world_xy is not None else None,
        }
        if self.world_xyz is not None:
            data["world_xyz"] = list(self.world_xyz)
        if self.visual_track_id is not None:
            data["visual_track_id"] = self.visual_track_id
        if self.class_scores is not None:
            data["class_scores"] = {str(k): v for k, v in self.class_scores.items()}
        if self.logits is not None:
            data["logits"] = {str(k): v for k, v in self.logits.items()}
        if self.calibrated_probability is not None:
            data.update(
                calibrated_probability=self.calibrated_probability, calibration_id=self.calibration_id,
                calibration_method=self.calibration_method,
                calibration_dataset=self.calibration_dataset, calibrator_hash=self.calibrator_hash,
            )
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Detection":
        if "raw_confidence" in data and "confidence" in data and data["raw_confidence"] != data["confidence"]:
            raise ValueError("raw_confidence disagrees with legacy confidence")
        return cls(
            class_id=data["class_id"],
            confidence=data["raw_confidence"] if "raw_confidence" in data else data["confidence"],
            bbox=tuple(data["bbox"]),
            world_xy=tuple(data["world_xy"]) if data.get("world_xy") is not None else None,
            world_xyz=tuple(data["world_xyz"]) if data.get("world_xyz") is not None else None,
            visual_track_id=data.get("visual_track_id"),
            class_scores=data.get("class_scores"),
            logits=data.get("logits"),
            calibrated_probability=data.get("calibrated_probability"),
            calibration_id=data.get("calibration_id"),
            calibration_method=data.get("calibration_method"),
            evidence_source=data.get("evidence_source", "raw_confidence"),
            calibration_dataset=data.get("calibration_dataset"),
            calibrator_hash=data.get("calibrator_hash"),
        )


@dataclass(eq=True)
class DetectionEvent:
    """一帧的检测结果，台账里一行一条。"""

    event_id: str = field(default_factory=lambda: new_id())
    frame_id: int = 0
    timestamp: str | None = field(default_factory=iso_now)
    detections: list[Detection] = field(default_factory=list)
    timestamp_s: float | None = None

    def add(self, detection: Detection) -> "DetectionEvent":
        self.detections.append(detection)
        return self

    def defect_detections(self, min_confidence: float = 0.0) -> list[Detection]:
        return [d for d in self.detections if d.is_defect and d.confidence >= min_confidence]

    @property
    def has_defect(self) -> bool:
        return any(d.is_defect for d in self.detections)

    def to_dict(self) -> dict[str, Any]:
        data = {
            "event_id": self.event_id,
            "frame_id": self.frame_id,
            "timestamp": self.timestamp,
            "detections": [d.to_dict() for d in self.detections],
        }
        if self.timestamp_s is not None:
            data["timestamp_s"] = self.timestamp_s
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DetectionEvent":
        return cls(
            event_id=data["event_id"],
            frame_id=int(data["frame_id"]),
            timestamp=data["timestamp"],
            detections=[Detection.from_dict(d) for d in data.get("detections", [])],
            timestamp_s=data.get("timestamp_s"),
        )

    def to_json(self, indent: int | None = None) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    @classmethod
    def from_json(cls, text: str) -> "DetectionEvent":
        return cls.from_dict(json.loads(text))


@dataclass(eq=True)
class TaskPoint:
    """巡检任务点（调度器输出，规划器输入）。"""

    x: float
    y: float
    yaw: float = 0.0
    reason: str = "inspection"   # inspection / defect_revisit
    task_id: str | None = None

    def __post_init__(self) -> None:
        self.x = float(self.x)
        self.y = float(self.y)
        self.yaw = float(self.yaw)
        if self.reason not in ("inspection", "defect_revisit"):
            raise ValueError(f"reason 只允许 inspection / defect_revisit，收到 {self.reason!r}")

    @property
    def xy(self) -> tuple[float, float]:
        return (self.x, self.y)

    def distance_to(self, xy: Sequence[float]) -> float:
        return math.hypot(self.x - float(xy[0]), self.y - float(xy[1]))

    def to_dict(self) -> dict[str, Any]:
        data = {"x": self.x, "y": self.y, "yaw": self.yaw, "reason": self.reason}
        if self.task_id is not None:
            data["task_id"] = self.task_id
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TaskPoint":
        return cls(x=data["x"], y=data["y"], yaw=data.get("yaw", 0.0),
                   reason=data.get("reason", "inspection"), task_id=data.get("task_id"))


@dataclass(eq=True)
class VelocityCommand:
    """决策线输出：标准速度指令。"""

    linear: float = 0.0     # m/s
    angular: float = 0.0    # rad/s
    stop: bool = False

    def __post_init__(self) -> None:
        self.linear = float(self.linear)
        self.angular = float(self.angular)
        self.stop = bool(self.stop)

    @classmethod
    def zero(cls, stop: bool = True) -> "VelocityCommand":
        return cls(0.0, 0.0, stop)

    @property
    def is_moving(self) -> bool:
        return not self.stop and (abs(self.linear) > 1e-9 or abs(self.angular) > 1e-9)

    def to_dict(self) -> dict[str, Any]:
        return {"linear": self.linear, "angular": self.angular, "stop": self.stop}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "VelocityCommand":
        return cls(linear=data.get("linear", 0.0), angular=data.get("angular", 0.0),
                   stop=data.get("stop", False))
