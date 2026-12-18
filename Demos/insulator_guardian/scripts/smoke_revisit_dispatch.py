"""Three deterministic, synthetic dispatch cases without detector inference."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.decision.astar import AStarConfig
from src.decision.map import GridMap
from src.decision.planner import Planner
from src.decision.scheduler import InspectionScheduler, SchedulerConfig
from src.integration.pipeline import Frame, InspectionPipeline, SimRobot
from src.integration.schema import Detection
from src.utils.io import save_json


def run_case(case: str, output: Path) -> dict:
    cells = np.zeros((20, 28), dtype=np.uint8)
    start = (2.25, 2.25)
    targets = [(4.25, 2.25), (9.25, 6.25)]
    anchor = (11.25, 2.25)
    if case == "B":
        cells[:, 8] = 1  # 0.5 m cells: continuous wall at world x=4 m
        start = (3.25, 2.25)
        targets = [(5.25, 2.25), (2.25, 5.75)]
        anchor = (2.25, 8.25)
    config = {
        "confirmation_mode": "target_lifecycle", "policy": "utility",
        "revisit_range": 0.75, "view_angles": 4,
        "utility": {"max_candidates": 16, "path_budget": 0.0 if case == "C" else 15.0,
                    "time_budget": 40.0, "lambda_path": 0.25, "lambda_time": 0.15},
    }
    if case == "C":
        targets = [(4.25, 3.75), (9.25, 6.25)]
    grid = GridMap(cells, 0.5)
    planner = Planner(grid, astar_cfg=AStarConfig(connectivity=4), inflate=False)
    scheduler = InspectionScheduler(SchedulerConfig.from_dict(config), grid, f"synthetic-{case}")

    def observations(_):
        return [
            Detection(2, confidence, (10, 10, 18, 18), world_xy=point)
            for point, confidence in zip(targets, (0.96, 0.61))
        ]

    pipe = InspectionPipeline(
        grid, planner=planner, scheduler=scheduler, detector=observations, robot=SimRobot(*start),
        inspect_points=[anchor], ledger_path=output / f"case_{case}.jsonl", dt=0.2,
    )
    for i in range(1, 4):
        pipe.process(Frame(frame_id=i, pose=pipe.robot.pose, timestamp_s=i * pipe.dt))
    pipe.step_index = 3
    record = pipe.tick()
    decision = scheduler.decision_log[-1]
    if case in {"A", "B"}:
        chosen = decision["candidates"][decision["selected_candidate_index"]]
        target = scheduler.lifecycle.tracks[chosen["track_id"]]
        assert target.position == targets[case == "B"] and record.task.reason == "defect_revisit"
    if case == "B":
        assert any(c["reason"] == "unreachable_outbound" for c in decision["candidates"])
    if case == "C":
        assert decision["decision"] == "continue_inspection" and record.task.xy == anchor
        assert record.command.is_moving
        assert all(c["over_path_budget"] for c in decision["candidates"])
    return {
        "scope": "synthetic_dispatch_behavior_only", "case": case, "synthetic_observations_xy": targets,
        "task_at_dispatch": record.task.to_dict(), "command": record.command.to_dict(),
        "config": config, "decision": decision,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    cases = [run_case(case, args.output) for case in ("A", "B", "C")]
    save_json(cases, args.output / "summary.json")
    for case in cases:
        decision = case["decision"]
        print(case["case"], decision["decision"], len(decision["candidates"]), case["task_at_dispatch"]["reason"])


if __name__ == "__main__":
    main()
