"""Freeze, pilot, run, replay and analyze the stage-five paired simulation."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml

from src.integration.paired_dispatch import digest, grid_for, metrics_from_journal, scene_inputs, simulate

CONFIG = ROOT / "configs/paired_dispatch.yaml"
SOURCE = sorted((ROOT / "src/decision").glob("*.py")) + sorted((ROOT / "src/integration").glob("*.py"))
SOURCE += [CONFIG, Path(__file__).resolve(), ROOT / "scripts/analyze_paired_dispatch.py"]


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def csv_table(path, rows):
    fields = sorted({key for row in rows for key in row})
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def journal_read(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def create_protocol():
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    weights = (ROOT / cfg["weight_reference"]).resolve()
    if (len(set(cfg["evaluation_seeds"])) != 24 or len(cfg["evaluation_seeds"]) != 24
            or set(cfg["development_seeds"]) & set(cfg["evaluation_seeds"])):
        raise ValueError("expected 24 unique evaluation seeds disjoint from development")
    result = {
        **cfg, "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "python": sys.version.split()[0], "dependencies": {k: version(k) for k in
            ("numpy", "PyYAML", "matplotlib")},
        "source_sha256": {p.relative_to(ROOT).as_posix(): file_hash(p) for p in SOURCE},
        "map_sha256": digest(grid_for(cfg["map"]).grid.tolist()),
        "weights": {"path": cfg["weight_reference"], "sha256": file_hash(weights),
                    "used_for_inference": False, "purpose": "historical detector identification only"},
        "scope": "simulated, raw_confidence, 24 paired seeds, calibration unavailable/data_gap",
        "reference_error_source": "medium_synthetic_error; historical cross-dataset metrics cannot identify injection rates",
        "controller_input": "one fixed-clock, localized synthetic station-stream per scenario-seed; no robot-view coupling",
        "method_definitions": {
            "B0": "fixed patrol; observations recorded but not sent to confirmation",
            "B1": "legacy K=1 threshold followed by common A* nearest dispatch",
            "B2": "legacy spatial K=2 windowed counter followed by common A* nearest dispatch",
            "B3": "target lifecycle and A* nearest dispatch", "B4": "same lifecycle and utility dispatch",
            "A1": "B4 without window, gap gate, or exponential evidence/freshness decay",
            "A2": "B4 with class-agnostic fixed spatial cell counts (no cross-cell target association)",
            "A3": "B4 with lambda_path=0, retaining time costs, reachability and both budgets",
            "A4": "blocked_data_gap",
        },
        "route": "same A* map and candidate limits; forecasts reserve cumulative extra distance and time; collision term unavailable",
        "benefit_formula": "E/(E+confirm_evidence) * min(unique_frames/min_unique_frames,1) * 2**(-age_s/half_life_s)",
        "mission_end": "same step limit or idle grace after last observation; open tasks at step limit time out",
        "metrics_protocol": {
            "truth_match": "evaluator only; same class and nearest known position within configured radius at confirmation/creation",
            "rates": "first matched completions or unmatched true confirmation opportunities divided by number of simulated defects",
            "ghosts": "created/completed task whose creation position and class cannot match a simulated defect",
            "delay": "mean first matched confirmation minus fixed earliest scheduled observation time",
            "path": "sum distance between executed XY samples including initial pose; per true revisit divides by first completions",
            "elapsed": "last mission step times dt, not host runtime",
            "timeouts": "task_timed_out transitions including step limit",
            "collisions": "number of entries into clearance < robot radius; min clearance is minimum sampled centre distance",
            "dispatch_rejections": "counts at each logged decision, including repeated evaluation",
            "unavailable": "JSON null / empty CSV when not applicable; no replacement with zero",
        },
        "analysis_plan": {
            "independent_unit": "scenario-seed; per scenario inference; cross-scenario descriptives only",
            "interval": "paired percentile bootstrap on differences; two-sided 95%",
            "main_test": "two-sided Monte Carlo paired sign flips; fixed seed, +1 correction",
            "sensitivity": "exact two-sided sign test excluding ties; no inference if no pairs",
            "effect": "paired standardized mean difference dz; blank when zero variance",
            "holm_family": "four preregistered method contrasts × two primary endpoints × three main scenarios",
            "acceptance": (
                "Each B4-B1 and B4-B2 main cell must have lower CI >= -margin for true completion. "
                "For each comparator require corrected ghost completions reduction (or path/time reduction with completion "
                "difference magnitude <= margin and bootstrap CI excluding zero) on at least two main scenes, "
                "and correlated_fp completion noninferiority and ghost or path/time reduction. "
                "Require a majority of paired seeds to improve on each claimed endpoint."
            ),
        },
        "run_order": "pilot both development seeds with B0-B4 and replay check; then scenarios in YAML order, seed order, B0-B4 and A1-A3",
        "outputs": "protocol.json; inputs/<scenario>/<seed>/{public,truth}.json; runs/<scenario>/<seed>/<method>/{events.jsonl.gz,result.json}; analysis files",
    }
    result["protocol_hash"] = digest(result)
    return result


def assert_protocol(protocol):
    expected = create_protocol()
    if protocol["protocol_hash"] != expected["protocol_hash"] or digest({
        k: v for k, v in protocol.items() if k != "protocol_hash"
    }) != protocol["protocol_hash"]:
        raise ValueError("code, environment, config, map or weights changed; freeze a new experiment")


def input_dir(root, scene, seed):
    return root / "inputs" / scene / str(seed)


def run_dir(root, scene, seed, method):
    return root / "runs" / scene / str(seed) / method


def prepare(root, protocol, scene, seed):
    path = input_dir(root, scene, seed)
    public, private = scene_inputs(protocol, scene, seed)
    if path.exists():
        if read(path / "public.json") != public or digest(read(path / "truth.json")) != digest(private):
            raise ValueError(f"saved paired inputs differ: {path}")
        return
    path.mkdir(parents=True)
    write(path / "public.json", public)
    write(path / "truth.json", private)


def run_job(args):
    base, protocol, scene, seed, method = args
    path = run_dir(base, scene, seed, method)
    if (path / "result.json").is_file():
        result = read(path / "result.json")
        if result["protocol_hash"] != protocol["protocol_hash"]:
            raise ValueError(f"result belongs to a different protocol: {path}")
        return result
    path.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    result = {"scenario": scene, "seed": seed, "method": method, "protocol_hash": protocol["protocol_hash"]}
    try:
        source = input_dir(base, scene, seed)
        public = read(source / "public.json")
        journal, config = simulate(protocol, public, method)
        with gzip.open(path / "events.jsonl.gz", "xt", encoding="utf-8", compresslevel=3) as stream:
            for row in journal:
                stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
        truth = read(source / "truth.json")["truth"]
        saved = journal_read(path / "events.jsonl.gz")
        result.update(status="ok", public_input_hash=digest(public), journal_hash=digest(saved),
                      config_hash=digest(config), **metrics_from_journal(protocol, saved, truth))
    except Exception:
        result.update(status="failed", error=traceback.format_exc())
    result["wall_s"] = time.perf_counter() - start
    write(path / "result.json", result)
    return result


def validate_pair(rows, methods):
    if {row["method"] for row in rows} != set(methods) or any(row["status"] != "ok" for row in rows):
        return False
    return len({row["public_input_hash"] for row in rows}) == 1


def pilot(root, protocol):
    assert_protocol(protocol)
    methods = protocol["methods"]
    results = []
    for seed in protocol["development_seeds"]:
        scene, base = "medium_synthetic_error", root / "pilot"
        prepare(base, protocol, scene, seed)
        pair = [run_job((base, protocol, scene, seed, method)) for method in methods]
        if not validate_pair(pair, methods):
            raise RuntimeError(f"pilot shared-input validation failed: {pair}")
        src = input_dir(base, scene, seed)
        public, truth = read(src / "public.json"), read(src / "truth.json")["truth"]
        assert all(not {"truth", "observation_provenance"}.intersection(row) for row in public["frames"])
        assert not any("calibrated_probability" in d for row in public["frames"] for d in row["detections"])
        for row in pair:
            journal, _ = simulate(protocol, public, row["method"])
            assert digest(journal) == row["journal_hash"]
            metrics = metrics_from_journal(protocol, journal, truth)
            assert all(row[k] == value for k, value in metrics.items())
            assert metrics["tasks_created"] <= 30
            assert metrics["total_path_m"] <= protocol["mission"]["max_steps"] * protocol["mission"]["dt_s"] * protocol["mission"]["v_max_mps"] + .01
        assert pair[0]["tasks_created"] == 0 and all(r["tasks_created"] > 0 for r in pair[1:])
        results.extend(pair)
        print(f"pilot {seed}: replay and metrics verified", flush=True)
    write(root / "pilot_gate.json", {"status": "passed", "protocol_hash": protocol["protocol_hash"],
                                    "runs": len(results), "checks": ["paired_input", "truth_isolation",
                                    "replay_byte_equivalence", "metric_reconstruction", "task_and_path_bounds"],
                                    "rows": results})


def required_runs(root, protocol):
    for scene in protocol["scenarios"]:
        for seed in protocol["evaluation_seeds"]:
            for method in protocol["methods"] + protocol["ablations"]:
                yield root, protocol, scene, seed, method


def formal(root, protocol, jobs):
    assert_protocol(protocol)
    gate = read(root / "pilot_gate.json")
    if gate["status"] != "passed" or gate["protocol_hash"] != protocol["protocol_hash"]:
        raise ValueError("formal run requires a passed pilot on the same protocol")
    if (root / "runs.csv").exists():
        raise FileExistsError("formal results already finalized")
    for scene in protocol["scenarios"]:
        for seed in protocol["evaluation_seeds"]:
            prepare(root, protocol, scene, seed)
    queue = list(required_runs(root, protocol))
    results = []
    with ProcessPoolExecutor(max_workers=jobs) as executor:
        for result in executor.map(run_job, queue, chunksize=4):
            results.append(result)
            if len(results) % 48 == 0 or len(results) == len(queue):
                print(f"{len(results)}/{len(queue)} completed", flush=True)
    csv_table(root / "runs.csv", results)
    write(root / "failed_runs.json", [row for row in results if row["status"] != "ok"])
    write(root / "run_counts.json", {"runs": len(results), "successful": sum(r["status"] == "ok" for r in results),
                                     "calibration_ablation": "blocked_data_gap"})


def replay(root, protocol, scene, seed, method):
    assert_protocol(protocol)
    path = input_dir(root, scene, seed)
    public, truth = read(path / "public.json"), read(path / "truth.json")["truth"]
    journal, _ = simulate(protocol, public, method)
    stored = read(run_dir(root, scene, seed, method) / "result.json")
    assert digest(journal) == stored["journal_hash"]
    print(json.dumps(metrics_from_journal(protocol, journal, truth), ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "pilot", "formal", "replay", "analyze"))
    parser.add_argument("--experiment", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--scene")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--method")
    args = parser.parse_args()
    if args.action == "freeze":
        protocol = create_protocol()
        root = (ROOT / protocol["output_parent"] / f'{protocol["version"]}-{protocol["protocol_hash"][:12]}').resolve()
        root.mkdir(parents=True)
        target = root / "protocol.json"
        if target.exists():
            assert_protocol(read(target))
        else:
            write(target, protocol)
        print(root)
        return
    if args.experiment is None:
        parser.error("--experiment is required")
    root = args.experiment.resolve()
    protocol = read(root / "protocol.json")
    if args.action == "pilot":
        pilot(root, protocol)
    elif args.action == "formal":
        formal(root, protocol, args.jobs)
    elif args.action == "analyze":
        from analyze_paired_dispatch import analyze
        analyze(root, protocol)
    else:
        replay(root, protocol, args.scene, args.seed, args.method)


if __name__ == "__main__":
    main()
