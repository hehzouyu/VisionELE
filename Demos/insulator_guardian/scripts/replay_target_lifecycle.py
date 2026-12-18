"""Inspect target lifecycle behavior on a single cached video stream."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.decision.scheduler import InspectionScheduler, SchedulerConfig
from src.integration.detection_cache import CacheReplay, DetectionCache
from src.integration.pipeline import Frame, InspectionPipeline
from src.integration.scene import build_inspection_field
from src.utils.config import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--media-id", required=True)
    parser.add_argument("--output", type=Path, required=True, help="New directory for summary and logs")
    args = parser.parse_args()

    cache = DetectionCache.load(args.cache)
    if cache.source != "real_video":
        parser.error("a real_video cache is required")
    replay = CacheReplay(cache, args.media_id)
    frames = sorted(
        (row for row in cache.frames if row.media_id == args.media_id),
        key=lambda row: (row.event.timestamp_s is None, row.event.timestamp_s or 0, row.event.frame_id),
    )
    cfg = SchedulerConfig.from_dict(load_config("decision")["scheduler"])
    cfg.confirmation_mode = "target_lifecycle"
    gridmap = build_inspection_field().gridmap
    scheduler = InspectionScheduler(cfg, gridmap, replay.stream_id)
    pipeline = InspectionPipeline(gridmap, scheduler=scheduler, replay=replay)
    tasks = []
    for row in frames:
        _, created = pipeline.process(Frame(frame_id=row.event.frame_id))
        tasks.extend(task.task_id for task in created)

    lifecycle = scheduler.lifecycle
    defects = [det for row in frames for det in row.event.detections if det.is_defect]
    threshold = lifecycle.cfg.min_observation_confidence
    result = {
        "scope": "lifecycle_behavior_only",
        "dataset": cache.dataset,
        "media_id": args.media_id,
        "cache": str(args.cache.resolve()),
        "config": asdict(lifecycle.cfg),
        "frames": len(frames),
        "detections": sum(len(row.event.detections) for row in frames),
        "defect_class_detections": len(defects),
        "defect_detections_below_threshold": sum(d.confidence < threshold for d in defects),
        "eligible_defect_detections": sum(d.confidence >= threshold for d in defects),
        "unlocalized_detections": sum(d.world_xy is None for row in frames for d in row.event.detections),
        "localization_rejections": sum(r["kind"] == "observation_rejected" for r in lifecycle.log),
        "observations_without_compatible_track": sum(
            r["kind"] == "observation" and r["reason"] == "first_observation" for r in lifecycle.log
        ),
        "ignored_frames": sum(r["kind"] == "frame_ignored" for r in lifecycle.log),
        "track_count": len(lifecycle.tracks),
        "tracks": [track.summary() for track in lifecycle.tracks.values()],
        "tasks_created": len(tasks),
        "duplicate_task_creations": len(tasks) - len(set(tasks)),
        "task_links_suppressed": sum(r["kind"] == "task_suppressed" for r in lifecycle.log),
    }
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                              encoding="utf-8")
    with (args.output / "lifecycle.jsonl").open("w", encoding="utf-8") as stream:
        for record in lifecycle.log:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"{result['track_count']} tracks, {result['localization_rejections']} localization rejections,"
          f" {result['duplicate_task_creations']} duplicate tasks -> {args.output}")


if __name__ == "__main__":
    main()
