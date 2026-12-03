"""对连续误检工况运行完整的投影误差与候选关联半径网格。"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import statistics
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from sim_noise import ProjectionNoise, load_config, run_case


def run_trial(job):
    config, seed, sigma, bias, radius = job
    row = run_case(
        load_config("decision"), load_config("pipeline"),
        config["p_miss"], config["p_fp"], seed, config["max_steps"], ledger=None,
        confirm_frames=config["confirm_frames"], confirm_window=config["confirm_window"],
        use_belief=config["use_belief"], max_consecutive_defects=config["max_consecutive_defects"],
        fp_mode=config["fp_mode"], burst_len=config["burst_len"], confirm_radius=radius,
        projection_noise=ProjectionNoise(sigma, (bias, 0.0)),
    )
    return {"sigma_m": sigma, "bias_x_m": bias, **row}


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["sigma_m"], row["bias_x_m"], row["confirm_radius"]].append(row)

    summary = []
    for (sigma, bias, radius), runs in sorted(groups.items()):
        summary.append(dict(
            sigma_m=sigma, bias_x_m=bias, confirm_radius_m=radius, runs=len(runs),
            truth_found=sum(r["true_defects_found"] for r in runs),
            truth_total=sum(r["truth_defect_count"] for r in runs),
            truth_revisit_rate=sum(r["true_defects_found"] for r in runs)
            / sum(r["truth_defect_count"] for r in runs),
            all_truth_tasks_complete=sum(
                r["true_defects_found"] == r["truth_defect_count"] and r["inspection_completed"] == 4
                for r in runs
            ),
            converged=sum(r["converged"] for r in runs),
            ghost_tasks_created=sum(r["ghost_tasks_created"] for r in runs),
            mean_ghost_tasks=statistics.mean(r["ghost_tasks_created"] for r in runs),
            collisions=sum(r["collisions"] for r in runs),
            footprint_collision_steps=sum(r["footprint_collision_steps"] for r in runs),
            mean_steps=statistics.mean(r["steps"] for r in runs),
        ))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, required=True)
    args = parser.parse_args()
    config = load_config("projection_sensitivity")
    jobs = [
        (config, seed, sigma, bias, radius)
        for sigma, bias, radius, seed in itertools.product(
            config["sigma_m"], config["bias_m"], config["confirm_radius_m"], config["seeds"],
        )
    ]
    args.out_dir.mkdir(parents=True, exist_ok=False)
    rows = []
    with (args.out_dir / "runs.jsonl").open("x", encoding="utf-8") as raw:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for done, row in enumerate(pool.map(run_trial, jobs), start=1):
                raw.write(json.dumps(row, allow_nan=False) + "\n")
                rows.append(row)
                if done % len(config["seeds"]) == 0:
                    raw.flush()
                    print(f"{done}/{len(jobs)}", flush=True)

    summary = summarize(rows)
    with (args.out_dir / "summary.csv").open("x", encoding="utf-8-sig", newline="") as report:
        writer = csv.DictWriter(report, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    (args.out_dir / "experiment.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )


if __name__ == "__main__":
    main()
