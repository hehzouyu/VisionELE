"""Fit, evaluate or apply temperature scaling without running the detector."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.integration.detection_cache import DetectionCache
from src.integration.schema import CLASS_NAMES
from src.vision.confidence_calibration import (
    BINS, EPSILON, IOU_THRESHOLD, METHOD, MIN_PER_OUTCOME, ROLES, TEMPERATURE_BOUNDS, THRESHOLDS,
    GroundTruth, apply_calibrator, canonical_hash, detector_signature, evaluate, fit_temperature,
    load_calibrator, match_frame, validate_partition,
)

PROTOCOL = {
    "version": 1, "method": METHOD, "iou": IOU_THRESHOLD, "class_names": CLASS_NAMES,
    "ignore": "same_class_only_after_regular_and_duplicate_checks",
    "matching": "raw_score_descending_then_prediction_index; iou_descending_then_truth_id",
    "invalid_prediction": "count_as_fp", "invalid_truth": "abort",
    "bins": BINS, "binning": ["equal_width", "equal_count"], "thresholds": THRESHOLDS,
    "temperature_bounds": TEMPERATURE_BOUNDS, "epsilon": EPSILON, "min_per_outcome": MIN_PER_OUTCOME,
    "implementation_sha256": {
        name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        for name in ("scripts/calibrate_confidence.py", "src/vision/confidence_calibration.py")
    },
}


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


SPLIT_ROLES = {"calibration": "calibration", "validation": "internal_validation", "test": "final_test"}


def check_frozen_role(split: dict, role: str) -> None:
    from src.vision.source_groups import validate_frozen_split

    validate_frozen_split(split)
    needed = ("calibration", "internal_validation") if role == "calibration" else (SPLIT_ROLES[role],)
    for name in needed:
        counts = split["roles"][name]
        if counts["status"] == "data_gap" or not counts["images"]:
            raise ValueError(f"frozen split has data_gap for {name}")


def read_partition(path: Path, split: dict | None = None) -> dict:
    partition = read_json(path)
    if (partition.get("audit_status") != "verified" or not partition.get("grouping_evidence")
            or not partition.get("s3_exclusion_evidence")):
        raise ValueError("partition requires documented grouping and verified S3 exclusions")
    roles = ROLES
    if split is not None:
        if partition.get("frozen_split_hash") != canonical_hash(split):
            raise ValueError("partition does not match the supplied frozen split")
        roles = tuple(role for role in ROLES if split["roles"][SPLIT_ROLES[role]]["status"] != "data_gap")
        selected = {p for p, row in split["images"].items() if row["role"] is not None}
        source_paths = [row["source_path"] for row in partition["frames"]]
        if len(source_paths) != len(selected) or set(source_paths) != selected:
            raise ValueError("partition must cover exactly the selected frozen images")
        for row in partition["frames"]:
            image = split["images"][row["source_path"]]
            if (image["role"] != SPLIT_ROLES[row["role"]] or image["sha256"] != row["media_sha256"]
                    or image["source_group_id"] != row["source_group_id"]
                    or row["source_group_id"] not in row["groups"] or image["dataset"] != row["dataset"]):
                raise ValueError("partition row disagrees with frozen image provenance")
    elif partition.get("frozen_split_hash") is not None:
        raise ValueError("pass the frozen split used to construct this partition")
    validate_partition(partition["frames"], set(partition["excluded_groups"]),
                       set(partition["excluded_media_sha256"]), required_roles=roles)
    if set(partition["annotation_hashes"]) != set(roles):
        raise ValueError("freeze each role's annotation hash before fitting")
    cache_roles = {}
    registered_hashes = partition["cache_hashes"]
    if set(registered_hashes) != {row["cache"] for row in partition["frames"]}:
        raise ValueError("raw cache hashes must cover all registered cache files")
    for row in partition["frames"]:
        cache = (path.parent / row["cache"]).resolve()
        if cache_roles.setdefault(cache, row["role"]) != row["role"]:
            raise ValueError("raw cache files must be separate for each role")
    return partition


def load_role(path: Path, annotations_path: Path, partition: dict, role: str):
    encoded = annotations_path.read_bytes()
    if hashlib.sha256(encoded).hexdigest() != partition["annotation_hashes"][role]:
        raise ValueError("annotation bytes do not match the frozen role hash")
    annotations = json.loads(encoded)
    rows = sorted((r for r in partition["frames"] if r["role"] == role), key=lambda r: r["event_id"])
    if set(annotations) != {row["event_id"] for row in rows}:
        raise ValueError("annotation IDs must cover exactly this role, including empty frames")
    inventory = defaultdict(list)
    for row in rows:
        inventory[(path.parent / row["cache"]).resolve()].append(row)
    datasets = defaultdict(lambda: {"frames": 0, "truth_count": 0, "matches": []})
    frame_rows = []
    signatures = set()
    for cache_path, registered in sorted(inventory.items()):
        with cache_path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if any(digest != partition["cache_hashes"][row["cache"]] for row in registered):
            raise ValueError(f"cache bytes differ from frozen manifest: {cache_path}")
        cache = DetectionCache.load(cache_path)
        if cache.source == "simulation" or "calibration" in cache.inference:
            raise ValueError("evaluation requires raw real-data caches")
        signatures.add(detector_signature(cache))
        cached = {f.event.event_id: f for f in cache.frames}
        for row in registered:
            event_id = row["event_id"]
            frame = cached[event_id]
            if frame.media_sha256 != row["media_sha256"] or cache.dataset != row["dataset"]:
                raise ValueError(f"cache provenance mismatch for {event_id}")
            if any(d.calibrated_probability is not None for d in frame.event.detections):
                raise ValueError("evaluation requires original, uncalibrated detection rows")
            truths = [GroundTruth(t["truth_id"], t["class_id"], tuple(t["bbox"]),
                                  t.get("ignore", False)) for t in annotations[event_id]]
            matches = match_frame(frame.event, truths)
            truth_count = sum(not truth.ignore for truth in truths)
            used = {m.truth_id for m in matches if m.y == 1}
            frame_rows.append({
                "event_id": event_id, "dataset": cache.dataset, "media_id": frame.media_id,
                "source_group_id": row.get("source_group_id"), "role": SPLIT_ROLES[role],
                "weight_sha256": cache.weights["sha256"],
                "truth_count": truth_count,
                "unmatched_truth_ids": [t.truth_id for t in truths if not t.ignore and t.truth_id not in used],
                "matches": [asdict(m) for m in matches],
            })
            metrics = datasets[cache.dataset]
            metrics["frames"] += 1
            metrics["truth_count"] += truth_count
            metrics["matches"].extend(matches)
    if len(signatures) != 1:
        raise ValueError("all rows must use the same frozen detector signature")
    return datasets, frame_rows, signatures.pop()


def reliability_plot(path: Path, groups: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, grid = plt.subplots(len(groups), 2, figsize=(9, 3.6 * len(groups)), squeeze=False)
    for (dataset, summary), axes in zip(groups.items(), grid):
        for name, ax in zip(("equal_width", "equal_count"), axes):
            ax.plot((0, 1), (0, 1), "--", color="#777777")
            for key, color in (("uncalibrated", "#2b5595"), ("calibrated", "#b54832")):
                if key not in summary:
                    continue
                bins = [b for b in summary[key]["bins"][name] if b["n"]]
                if bins:
                    ax.plot([b["mean_confidence"] for b in bins], [b["accuracy"] for b in bins],
                            marker="o", color=color, label=key)
            ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean score", ylabel="Observed correctness",
                   title=f"{dataset} · {name.replace('_', ' ')}")
            if ax.get_legend_handles_labels()[1]:
                ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def report(output: Path, role: str, datasets: dict, frames: list[dict], frozen: dict | None) -> None:
    groups = {}
    temperature = frozen["fit"]["temperature"] if frozen else None
    for dataset, data in datasets.items():
        rows, labels = data["matches"], data["truth_count"]
        before = evaluate(rows, labels)
        summary = {"frames": data["frames"], "uncalibrated": before}
        if temperature is not None:
            after = evaluate(rows, labels, temperature)
            summary["calibrated"] = after
            if before["scored_predictions"]:
                summary["delta_after_minus_before"] = {
                    **{k: after[k] - before[k] for k in ("brier", "nll")},
                    "ece": {k: after["ece"][k] - before["ece"][k] for k in before["ece"]},
                }
        groups[dataset] = summary
    write_json(output / "metrics.json", {
        "role": role, "calibration_id": frozen["calibration_id"] if frozen else None,
        "protocol": PROTOCOL, "by_dataset": groups,
    })
    with (output / "matches.jsonl").open("x", encoding="utf-8") as stream:
        for frame in frames:
            stream.write(json.dumps(frame, ensure_ascii=False) + "\n")
    reliability_plot(output / "reliability.png", groups)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("fit", "evaluate"):
        sub = subparsers.add_parser(command)
        sub.add_argument("--partition", type=Path, required=True)
        sub.add_argument("--annotations", type=Path, required=True)
        sub.add_argument("--run-dir", type=Path, required=True)
        sub.add_argument("--frozen-split", type=Path)
        if command == "evaluate":
            sub.add_argument("--role", choices=("validation", "test"), required=True)
    apply = subparsers.add_parser("apply")
    apply.add_argument("--cache", type=Path, required=True)
    apply.add_argument("--calibrator", type=Path, required=True)
    apply.add_argument("--output", type=Path, required=True)
    apply.add_argument("--frozen-split", type=Path)
    args = parser.parse_args()
    split = read_json(args.frozen_split) if args.frozen_split else None
    if args.command == "apply":
        derived = apply_calibrator(DetectionCache.load(args.cache), args.calibrator, split)
        print(derived.save(args.output))
        return 0

    role = "calibration" if args.command == "fit" else args.role
    if split is not None:
        check_frozen_role(split, role)
    partition = read_partition(args.partition, split)
    partition_hash = canonical_hash(partition)
    protocol_hash = canonical_hash(PROTOCOL)
    calibrator_path = args.run_dir / "calibrator.json"
    output = args.run_dir / role
    if output.exists() or (args.command == "fit" and args.run_dir.exists()):
        raise FileExistsError(f"run or role already started: {output}")
    frozen = None
    if args.command == "evaluate":
        frozen = load_calibrator(calibrator_path)
        if frozen["partition_hash"] != partition_hash or frozen["protocol_hash"] != protocol_hash:
            raise ValueError("partition or protocol differs from the frozen calibration")
        if role == "test":
            validation = read_json(args.run_dir / "validation" / "metrics.json")
            if validation["calibration_id"] != frozen["calibration_id"]:
                raise ValueError("finish validation under the same frozen calibrator first")
        # Claim the test run before reading its annotations.
        output.mkdir()
    datasets, frames, signature = load_role(args.partition, args.annotations, partition, role)
    if split is not None and any(frame["weight_sha256"] != split["weight_sha256"] for frame in frames):
        raise ValueError("cached detector weights disagree with the frozen split")
    if args.command == "fit":
        labeled = {name: [m for m in data["matches"] if m.y is not None] for name, data in datasets.items()}
        matches = [m for rows in labeled.values() for m in rows]
        coverage = {
            "datasets_with_scored_boxes": sorted(name for name, rows in labeled.items() if rows),
            "classes_with_scored_boxes": sorted({m.predicted_class_id for m in matches}),
        }
        if split is not None and min(map(len, coverage.values())) < 2:
            fit = {
                "status": "insufficient_dataset_or_class_coverage", "converged": False,
                "temperature": None, "sample_count": len(matches),
                "positive": sum(m.y == 1 for m in matches), "negative": sum(m.y == 0 for m in matches),
            }
        else:
            fit = fit_temperature(matches, role=role)
        args.run_dir.mkdir(parents=True)
        output.mkdir()
        write_json(args.run_dir / "fit.json", {
            **fit, "coverage": coverage, "partition_hash": partition_hash, "protocol_hash": protocol_hash,
            "frame_counts": {name: data["frames"] for name, data in datasets.items()},
        })
        if fit["status"] == "ok":
            body = {"method": METHOD, "fit": fit, "partition_hash": partition_hash,
                    "protocol_hash": protocol_hash, "detector_signature": signature,
                    "calibration_dataset": "+".join(sorted(datasets))}
            if split is not None:
                body.update(frozen_split_hash=canonical_hash(split), grouping_version=split["grouping_version"])
            body["calibration_id"] = f"temp-{canonical_hash(body)[:16]}"
            frozen = dict(body, calibrator_hash=canonical_hash(body))
            write_json(calibrator_path, frozen)
    elif frozen["detector_signature"] != signature:
        raise ValueError("detector signature differs from the frozen calibration")
    report(output, role, datasets, frames, frozen)
    print(f"{role}: {output}")
    return 0 if frozen is not None else 2


if __name__ == "__main__":
    raise SystemExit(main())
