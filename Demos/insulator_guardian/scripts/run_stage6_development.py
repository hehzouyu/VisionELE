"""Run independent development-only timing diagnostics outside the stage-five baseline."""
from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
import gzip
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import yaml

from scripts.audit_stage5_failure import check_manifest, read, write_csv, write_json
from scripts.run_paired_dispatch import file_hash
from src.integration.paired_dispatch import digest, metrics_from_journal, scene_inputs, simulate

CONFIG = ROOT / "configs/stage6_development.yaml"
METRICS = ("true_revisit_rate", "ghost_completed", "ghost_created", "total_path_m",
           "total_time_s", "timeouts", "pending_tasks")


def validate_seeds(development, formal, future):
    if (len(development) != len(set(development)) or set(development) & set(formal)
            or set(development) & set(future) or set(future) & set(formal)):
        raise ValueError("development, previous evaluation and reserved future seeds must be disjoint")


def arm_protocol(protocol, override):
    cfg = deepcopy(protocol)
    if "mission" in override:
        cfg["mission"].update(override["mission"])
    if "scheduler" in override:
        cfg["scheduler"]["target_lifecycle"].update(override["scheduler"]["target_lifecycle"])
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--audit-output", type=Path, required=True)
    args = parser.parse_args()
    baseline, output = args.baseline.resolve(), args.audit_output.resolve()
    if output == baseline or output.is_relative_to(baseline):
        raise ValueError("development output must be outside the stage-five baseline")
    before = check_manifest(output / "baseline_manifest.json", baseline)
    protocol = read(baseline / "protocol.json")
    plan = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    seeds = plan["development_seeds"]
    validate_seeds(seeds, protocol["evaluation_seeds"], plan["reserved_future_confirmation_seeds"])
    if not set(protocol["development_seeds"]) <= set(seeds):
        raise ValueError("original development seeds must be preserved")
    if any(file_hash(ROOT / name) != sha for name, sha in protocol["source_sha256"].items()):
        raise ValueError("this timing diagnostic requires the frozen stage-five control code")
    dev = output / "development"
    dev.mkdir(exist_ok=False)
    execution = {
        **plan, "baseline_protocol_hash": protocol["protocol_hash"],
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "runner_sha256": file_hash(Path(__file__)), "config_sha256": file_hash(CONFIG),
    }
    execution["development_protocol_hash"] = digest(execution)
    write_json(dev / "protocol.json", execution)
    results = []
    for scene in plan["scenarios"]:
        for seed in seeds:
            public, private = scene_inputs(protocol, scene, seed)
            input_path = dev / "inputs" / scene / str(seed)
            input_path.mkdir(parents=True)
            write_json(input_path / "public.json", public)
            write_json(input_path / "truth.json", private)
            for arm, override in plan["arms"].items():
                cfg = arm_protocol(protocol, override)
                cfg["protocol_hash"] = digest([execution["development_protocol_hash"], arm, override])
                for method in plan["methods"]:
                    start = time.perf_counter()
                    journal, _ = simulate(cfg, public, method)
                    run_path = dev / "runs" / scene / str(seed) / arm / method
                    run_path.mkdir(parents=True)
                    with gzip.open(run_path / "events.jsonl.gz", "xt", encoding="utf-8") as stream:
                        for row in journal:
                            stream.write(json.dumps(row, allow_nan=False) + "\n")
                    result = {
                        "scene": scene, "seed": seed, "arm": arm, "method": method,
                        "public_input_hash": digest(public), "wall_s": time.perf_counter() - start,
                        **metrics_from_journal(cfg, journal, private["truth"]),
                        "inspection_points_completed": sum(
                            row["type"] == "task_completed" and row["task"]["reason"] == "inspection"
                            for row in journal),
                    }
                    write_json(run_path / "result.json", result)
                    results.append(result)
    grouped = defaultdict(list)
    for row in results:
        grouped[(row["scene"], row["arm"], row["method"])].append(row)
    summaries = []
    for (scene, arm, method), members in grouped.items():
        rows = {**dict(scene=scene, arm=arm, method=method),
                **{key: statistics.mean(r[key] for r in members) for key in METRICS},
                "inspection_points_completed": statistics.mean(r["inspection_points_completed"] for r in members),
                "mission_step_limits": sum(r["stop_reason"] == "mission_step_limit" for r in members)}
        summaries.append(rows)
    lookup = {(r["scene"], r["arm"], r["method"]): r for r in summaries}
    gates = []
    for arm in plan["arms"]:
        if arm == "reference":
            continue
        for scene in plan["scenarios"]:
            b4, b3, ref = [lookup[k] for k in ((scene, arm, "B4"), (scene, arm, "B3"),
                                               (scene, "reference", "B4"))]
            change = b4["true_revisit_rate"] - ref["true_revisit_rate"]
            ghost_change = b4["ghost_completed"] - ref["ghost_completed"]
            advantage = b4["true_revisit_rate"] - b3["true_revisit_rate"]
            gates.append({
                "scene": scene, "arm": arm, "b4_completion_delta": change, "b4_ghost_delta": ghost_change,
                "b4_minus_b3_completion": advantage,
                "passed": change >= plan["review_gate"]["minimum_b4_completion_gain_per_scenario"]
                and ghost_change <= plan["review_gate"]["maximum_b4_ghost_completion_increase_per_scenario"]
                and advantage > 0,
            })
    after = check_manifest(output / "baseline_manifest.json", baseline)
    write_csv(dev / "runs.csv", results)
    write_csv(dev / "summary.csv", summaries)
    write_json(output / "development_findings.json", {
        "baseline_files_verified_before": before, "baseline_files_verified_after": after,
        "protocol": execution, "runs": len(results), "summary": summaries, "screen": gates,
        "candidate_cleared_both_scenes": any(all(g["passed"] for g in gates if g["arm"] == arm)
                                             for arm in plan["arms"] if arm != "reference"),
    })
    print(f"finished {len(results)} development runs; {after} baseline files unchanged")


if __name__ == "__main__":
    main()
