"""巡检调度单测。

口径：调度器把「缺陷事件」翻译成「复检机位任务」。这里在 8×8 m 空地上验
任务顺序（缺陷优先）、缺陷去重（1 m 内只建一个任务）、完成后再检测不再入队
（_visited 生效）、以及生成的机位必须真的可通行。
"""
from __future__ import annotations

import pytest

from src.decision.scheduler import InspectionScheduler, SchedulerConfig
from src.integration.schema import Detection, DetectionEvent, TaskPoint


def _defect_event(x: float, y: float, *, cls: int = 1, conf: float = 0.9,
                  frame_id: int = 0) -> DetectionEvent:
    event = DetectionEvent(frame_id=frame_id)
    event.add(Detection(cls, conf, (100.0, 100.0, 200.0, 200.0), world_xy=(x, y)))
    return event


@pytest.fixture()
def scheduler(open_map) -> InspectionScheduler:
    return InspectionScheduler(SchedulerConfig(), open_map)


def test_inspection_points_keep_insertion_order(scheduler):
    points = scheduler.add_inspection_points([(1.0, 1.0), (2.0, 2.0), (3.0, 3.0)])
    assert [p.xy for p in points] == [(1.0, 1.0), (2.0, 2.0), (3.0, 3.0)]
    assert [p.xy for p in scheduler.pending()] == [(1.0, 1.0), (2.0, 2.0), (3.0, 3.0)]
    assert scheduler.queue_size == 3

    scheduler.add_inspection_point((4.0, 4.0))
    assert scheduler.pending()[-1].xy == (4.0, 4.0)


def test_defect_task_has_priority(scheduler):
    scheduler.add_inspection_points([(1.0, 1.0), (2.0, 2.0)])
    created = scheduler.submit(_defect_event(6.0, 6.0), current_pose=(1.0, 1.0))
    assert len(created) == 1
    assert created[0].reason == "defect_revisit"
    assert scheduler.next_task() is created[0]  # 取队首但不弹出
    assert scheduler.complete(created[0]) is True
    # 缺陷任务完成后，剩下的仍是巡检点
    assert [t.xy for t in scheduler.pending()] == [(1.0, 1.0), (2.0, 2.0)]


def test_same_defect_within_dedupe_radius_creates_one_task(scheduler):
    first = scheduler.submit(_defect_event(6.0, 6.0, frame_id=0), current_pose=(1.0, 1.0))
    assert len(first) == 1
    second = scheduler.submit(_defect_event(6.5, 6.0, frame_id=1), current_pose=(1.0, 1.0))
    assert second == []
    assert scheduler.stats["tasks_created"] == 1
    assert scheduler.stats["duplicates_skipped"] >= 1


def test_completed_defect_is_not_queued_again(scheduler):
    created = scheduler.submit(_defect_event(6.0, 6.0))
    task = scheduler.next_task()
    assert task is created[0]
    assert scheduler.complete(task) is True

    again = scheduler.submit(_defect_event(6.2, 6.1))
    assert again == []
    assert scheduler.stats["tasks_created"] == 1
    assert scheduler.stats["duplicates_skipped"] >= 1


def test_revisit_pose_is_traversable(open_map, scheduler):
    pose = scheduler.plan_revisit_pose((6.0, 6.0), current_pose=(1.0, 1.0))
    assert pose is not None
    x, y, yaw = pose
    assert bool(open_map.is_free_world(x, y)) is True
    distance = ((x - 6.0) ** 2 + (y - 6.0) ** 2) ** 0.5
    assert 2.9 < distance < 3.1  # 默认复检距离 3 m
    assert open_map.line_clear_world((x, y), (6.0, 6.0)) is True
    assert -3.1416 < yaw <= 3.1416


def test_low_confidence_defect_is_ignored(scheduler):
    event = _defect_event(6.0, 6.0, conf=0.2)
    assert scheduler.submit(event) == []
    assert scheduler.stats["tasks_created"] == 0


def test_sliding_window_expires_non_consecutive_hits(open_map):
    cfg = SchedulerConfig(confirm_frames=2, confirm_window=8)
    sched = InspectionScheduler(cfg, open_map)
    # 相隔 20 帧的两处同位置单帧噪点不应累加触发任务
    assert sched.submit(_defect_event(6.0, 6.0, frame_id=5), current_pose=(1.0, 1.0)) == []
    assert sched.submit(_defect_event(6.1, 6.0, frame_id=25), current_pose=(1.0, 1.0)) == []
    assert sched.stats["tasks_created"] == 0
    assert sched.stats["candidates_expired"] >= 1

    # 窗口内（间隔 3 帧）再次观测则正常确认建单
    created = sched.submit(_defect_event(6.0, 6.1, frame_id=28), current_pose=(1.0, 1.0))
    assert len(created) == 1
    assert sched.stats["tasks_created"] == 1


def test_fov_negative_observation_cancels_ghost_but_keeps_true_defect(open_map):
    cfg = SchedulerConfig(
        confirm_frames=2,
        confirm_window=10,
        use_belief=True,
        belief_hit=1.2,
        belief_miss=0.6,
        belief_spawn=2.0,
        belief_cancel=-0.4,
        belief_max=3.0,
    )
    sched = InspectionScheduler(cfg, open_map)
    # 连续两帧误检使 (6.0, 6.0) 入队成为待复检任务
    assert sched.submit(_defect_event(6.0, 6.0, frame_id=1), current_pose=(1.0, 1.0)) == []
    created = sched.submit(_defect_event(6.0, 6.0, frame_id=2), current_pose=(1.0, 1.0))
    assert len(created) == 1
    ghost_task = created[0]

    # 机器人靠近，(6.0, 6.0) 处于无遮挡相机视锥内，但连续多帧空检测 -> 主动核销幽灵单
    for fid in range(3, 12):
        empty_ev = DetectionEvent(frame_id=fid)
        sched.submit(empty_ev, current_pose=(3.5, 6.0, 0.0), is_in_fov=lambda x, y: True)

    assert sched.stats["tasks_cancelled"] == 1
    assert ghost_task in sched.pop_cancelled()
    assert sched.queue_size == 0


def test_occluded_defect_not_cancelled_by_fov_check():
    from src.decision.map import GridMap

    # 中间有一堵横墙隔开机器人 (1.0, 1.0) 与缺陷 (1.0, 4.0)
    ascii_map = "\n".join([
        "######",
        "#....#",
        "#....#",
        "######",
        "#....#",
        "######",
    ])
    gmap = GridMap.from_ascii(ascii_map, resolution=1.0)
    cfg = SchedulerConfig(confirm_frames=1, use_belief=True, belief_spawn=0.5, belief_miss=1.0, belief_cancel=0.0)
    sched = InspectionScheduler(cfg, gmap)
    created = sched.submit(_defect_event(1.5, 4.5, frame_id=1), current_pose=(1.5, 4.5))
    assert len(created) == 1

    # 机器人在墙另一侧 (1.5, 1.5)，即便几何 is_in_fov=True，视线被墙阻挡也不得扣减信念
    for fid in range(2, 10):
        sched.submit(DetectionEvent(frame_id=fid), current_pose=(1.5, 1.5, 1.57), is_in_fov=lambda x, y: True)
    assert sched.stats["tasks_cancelled"] == 0
    assert sched.queue_size == 1


def test_anti_starvation_quota_interleaves_inspection(open_map):
    cfg = SchedulerConfig(max_consecutive_defects=2)
    sched = InspectionScheduler(cfg, open_map)
    sched.add_inspection_points([(1.5, 1.5), (2.5, 1.5)])
    t1 = sched.submit(_defect_event(6.0, 6.0, frame_id=1), current_pose=(1.0, 1.0))[0]
    t2 = sched.submit(_defect_event(6.0, 2.0, frame_id=2), current_pose=(1.0, 1.0))[0]
    t3 = sched.submit(_defect_event(2.0, 6.0, frame_id=3), current_pose=(1.0, 1.0))[0]

    assert sched.next_task() is t1
    sched.complete(t1)
    assert sched.next_task() is t2
    sched.complete(t2)
    # 已连续完成 2 个缺陷复检，下一次必须让出队首给常规巡检点，防止饿死
    nxt = sched.next_task()
    assert nxt is not None and nxt.reason == "inspection"
    sched.complete(nxt)
    # 完成 1 个常规巡检后配额清零，恢复缺陷复检优先
    assert sched.next_task() is t3


def test_quarantine_suppresses_immediate_respawn_until_cooldown_expires(open_map):
    cfg = SchedulerConfig(
        confirm_frames=1,
        use_belief=True,
        belief_hit=1.2,
        belief_miss=1.0,
        belief_spawn=0.5,
        belief_cancel=0.0,
        quarantine_frames=20,
    )
    sched = InspectionScheduler(cfg, open_map)
    assert len(sched.submit(_defect_event(6.0, 6.0, frame_id=1), current_pose=(1.0, 1.0))) == 1
    # 连续两帧视锥负观测把幽灵任务核销，触发 [fid, fid+20] 隔离冷却
    sched.submit(DetectionEvent(frame_id=2), current_pose=(3.5, 6.0, 0.0), is_in_fov=lambda x, y: True)
    sched.submit(DetectionEvent(frame_id=3), current_pose=(3.5, 6.0, 0.0), is_in_fov=lambda x, y: True)
    assert sched.stats["tasks_cancelled"] == 1
    assert sched.queue_size == 0

    # 冷却期内（frame_id=10 < 3+20）同位置再次噪点命中不得立刻重建任务
    assert sched.submit(_defect_event(6.1, 6.0, frame_id=10), current_pose=(1.0, 1.0)) == []
    assert sched.stats["tasks_created"] == 1

    # 冷却期满后（frame_id=25 >= 23）若真实出现缺陷仍可重新建单
    recreated = sched.submit(_defect_event(6.0, 6.0, frame_id=25), current_pose=(1.0, 1.0))
    assert len(recreated) == 1
    assert sched.stats["tasks_created"] == 2


def test_confirmation_radius_separates_observations_without_changing_task_deduplication(open_map):
    config = SchedulerConfig.from_dict({
        "confirm_frames": 4,
        "confirm_window": 12,
        "confirm_radius": 0.30,
        "dedupe_radius": 1.0,
    })
    scheduler = InspectionScheduler(config, open_map)
    pose = (1.0, 1.0)
    for frame_id in (1, 2, 3):
        assert scheduler.submit(_defect_event(6.0, 6.0, frame_id=frame_id), pose) == []

    # 相邻的第二段观测不能作为第一个候选的第四帧。
    assert scheduler.submit(_defect_event(6.34, 6.0, frame_id=6), pose) == []
    created = scheduler.submit(_defect_event(6.04, 6.0, frame_id=7), pose)
    assert len(created) == 1

    # 建单后的同区域复检仍使用较宽的任务去重半径。
    for frame_id in (8, 9, 10, 11):
        assert scheduler.submit(_defect_event(6.34, 6.0, frame_id=frame_id), pose) == []
    assert scheduler.pending() == created

