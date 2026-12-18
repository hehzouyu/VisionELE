"""Audit source families, write review sheets and freeze an eligible-only split."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime
from itertools import combinations
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.audit_calibration_data import audited_digest
from src.vision.confidence_calibration import canonical_hash
from src.vision.source_groups import (
    CROPS, HASH_LIMITS, PIXELS, PIXEL_LIMITS, TRANSFORMS, aligned_pixels, freeze_split,
    groups_from_evidence, hash_candidates, image_features, pixel_key,
)

SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
LABEL_VERSION = "project_yolo_0normal_1flashover_2broken_v1"
METHOD = "source_family_v1"


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def s3_lists(root):
    names = ("train_orig", "train_deg", "train_mix", "val", "test", "test_deg")
    lists = {}
    manifest_hashes = {}
    for name in names:
        path = root / "DEG" / f"{name}.txt"
        manifest_hashes[name] = audited_digest(path)
        lists[name] = [f"DEG/{row.removeprefix('./').replace(chr(92), '/')}"
                       for row in path.read_text(encoding="utf-8-sig").splitlines() if row.strip()]
        if len(lists[name]) != len(set(lists[name])):
            raise ValueError(f"repeated path in {name}")
    if set(lists["train_mix"]) != set(lists["train_orig"]) | set(lists["train_deg"]):
        raise ValueError("S3 train_mix does not match recorded original and degraded sources")
    if any(set(lists[a]) & set(lists[b]) for a, b in combinations(("train_mix", "val", "test"), 2)):
        raise ValueError("S3 supplied manifests overlap by path")
    return lists, manifest_hashes


def read_inventory(root, lists):
    memberships = {p: role for role, keys in {
        "train": ("train_mix",), "validation": ("val",), "test": ("test", "test_deg"),
    }.items() for key in keys for p in lists[key]}
    paths = sorted({p.relative_to(root).as_posix() for dataset in ("FBID", "CPLID", "IDD")
                    for p in (root / dataset).rglob("*")
                    if p.is_file() and p.suffix.lower() in SUFFIXES
                    and p.parts[len(root.parts) + 1] in {"raw", "yolo", "string"}} | set(memberships))

    def inspect(path):
        dataset, section, *tail = path.split("/")
        primary = section == "yolo"
        sha = audited_digest(root / path)
        classes = []
        label_hash = None
        truth = []
        if primary:
            label = root / dataset / section / "labels" / tail[1] / (Path(path).stem + ".txt")
            label_hash = audited_digest(label)
            truth = [line.split() for line in label.read_text(encoding="utf-8").splitlines() if line.strip()]
            classes = sorted({int(row[0]) for row in truth})
        history = (dataset in {"CPLID", "IDD"} or "/test/" in path or memberships.get(path) == "test")
        return path, {
            "dataset": "FBID" if dataset == "DEG" else dataset, "view": section,
            "sha256": sha, "evaluation_copy": primary, "s3_role": memberships.get(path),
            "source_status": "needs_review", "scene_id": None, "video_id": None,
            "annotation_status": "unverified", "historically_evaluated": history,
            "classes": classes, "truth_boxes": len(truth), "label_sha256": label_hash,
            "canonical_labels": sorted(tuple(map(float, row)) for row in truth),
        }

    with ThreadPoolExecutor(max_workers=4) as pool:
        return dict(pool.map(inspect, paths))


def paired_degradation(root, lists, images):
    for base, degraded in (("train_orig", "train_deg"), ("test", "test_deg")):
        originals = {Path(p).name: p for p in lists[base]}
        variants = {Path(p).name: p for p in lists[degraded]}
        if originals.keys() != variants.keys() or len(originals) != len(lists[base]):
            raise ValueError(f"unmatched recorded degradation pairs: {base}")
        for name in sorted(originals):
            a, b = originals[name], variants[name]
            labels = [root / "DEG" / "labels" / Path(p).parent.name / f"{Path(p).stem}.txt" for p in (a, b)]
            if audited_digest(labels[0]) != audited_digest(labels[1]):
                raise ValueError(f"DEG pair labels disagree: {name}")
            source = f"FBID/yolo/images/{'train' if base == 'train_orig' else 'test'}/{name}"
            if images[source]["sha256"] != images[a]["sha256"]:
                raise ValueError(f"DEG origin does not match its FBID source: {name}")
            yield a, b


def contact_sheets(root, output, edges, maximum):
    output.mkdir()
    selected = edges if maximum == 0 else edges[:maximum]
    index = []
    for offset in range(0, len(selected), 10):
        page = Image.new("RGB", (780, 160 * min(10, len(selected) - offset)), "white")
        draw = ImageDraw.Draw(page)
        filename = f"pairs_{offset // 10 + 1:03d}.jpg"
        for line, edge in enumerate(selected[offset:offset + 10]):
            y = line * 160
            for col, field in enumerate(("left", "right")):
                name = edge[field]
                with Image.open(root / name) as source:
                    image = ImageOps.exif_transpose(source).convert("RGB")
                    image.thumbnail((365, 125))
                    if col == 1 and edge.get("pixel_transform") in TRANSFORMS:
                        transform = TRANSFORMS.index(edge["pixel_transform"])
                        if transform >= 4:
                            image = ImageOps.mirror(image)
                        image = image.rotate(90 * (transform % 4), expand=True)
                        image.thumbnail((365, 125))
                x = 390 * col
                page.paste(image, (x + 8, y + 20))
                draw.text((x + 5, y + 145), name, fill="black")
            draw.text((5, y + 2), f'{edge["pair_id"]}  {edge["method"]}  {edge["status"]}', fill="black")
            index.append({"pair_id": edge["pair_id"], "sheet": filename, "row": line + 1})
        page.save(output / filename, quality=86)
    if index:
        write_csv(output / "index.csv", index)
    return len(index)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frozen-at", required=True, help="Fixed ISO 8601 snapshot timestamp")
    parser.add_argument("--contact-limit", type=int, default=120, help="0 writes all pairs")
    args = parser.parse_args()
    if datetime.fromisoformat(args.frozen_at).tzinfo is None or args.contact_limit < 0:
        parser.error("use a timezone-aware frozen-at and a nonnegative contact-limit")
    args.output.mkdir(parents=True, exist_ok=False)
    root = args.data_root.resolve()
    lists, manifest_hashes = s3_lists(root)
    images = read_inventory(root, lists)
    exact = defaultdict(list)
    for path, row in images.items():
        exact[row["sha256"]].append(path)
    edges = []

    def edge(a, b, method, status="confirmed", **extra):
        edges.append({"left": a, "right": b, "method": method, "status": status,
                      "human_review": "not_reviewed", **extra})

    for paths in exact.values():
        for path in paths[1:]:
            edge(paths[0], path, "sha256_exact")
    degradation_pairs = list(paired_degradation(root, lists, images))
    for a, b in degradation_pairs:
        edge(a, b, "documented_deg_manifest_with_source_and_label_hash")
    names = sorted(paths[0] for paths in exact.values())
    representative_index = {images[name]["sha256"]: number for number, name in enumerate(names)}
    meta_by_name = {name: exact[images[name]["sha256"]] for name in names}
    print(f"inventory: {len(images)} files, {len(names)} unique byte contents", flush=True)

    def features(name):
        with Image.open(root / name) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            rgb, h = image_features(image)
            return image.size, rgb, h

    with ThreadPoolExecutor(max_workers=4) as pool:
        data = list(pool.map(features, names))
    normalized = defaultdict(list)
    hints = defaultdict(set)
    for i, name in enumerate(names):
        normalized[pixel_key(data[i][1])].append(name)
        for alias in meta_by_name[name]:
            match = re.fullmatch(r"(\d+)[a-zA-Z]?", Path(alias).stem)
            if images[alias]["dataset"] == "FBID" and match:
                hints[match[1]].add(i)
    for paths in normalized.values():
        for name in paths[1:]:
            edge(paths[0], name, "normalized_rgb_exact_under_d4")

    candidates = hash_candidates(np.array([row[2] for row in data]))
    degradation_retrieval = {}
    for split_name, directory in (("train", "train_orig"), ("historical_test", "test_orig")):
        reference = [(a, b) for a, b in degradation_pairs if Path(a).parent.name == directory]
        n_retrieved = sum(
            tuple(sorted((representative_index[images[a]["sha256"]], representative_index[images[b]["sha256"]])))
            in candidates for a, b in reference
        )
        degradation_retrieval[split_name] = {"known_pairs": len(reference), "hash_candidates": n_retrieved}
    named_pairs = {pair for ids in hints.values() for pair in combinations(sorted(ids), 2)}
    for key in sorted(set(candidates) | named_pairs):
        i, j = key
        a, b = names[i], names[j]
        size_a, rgb_a, _ = data[i]
        size_b, rgb_b, _ = data[j]
        evidence = aligned_pixels(rgb_a, rgb_b, size_a, size_b)
        info = {"numeric_filename_hint": key in named_pairs}
        if key in candidates:
            score, crop, tp, full, transformed, ph, dh, ah = candidates[key]
            info.update(hash_distance_sum=score, phash_distance=ph, dhash_distance=dh, ahash_distance=ah,
                        crop_index=crop, hash_transform=TRANSFORMS[tp], full_hash_image=names[full],
                        transformed_hash_image=names[transformed])
        if evidence:
            edge(a, b, "aligned_rgb_residual", **info, **evidence)
        else:
            edge(a, b, "perceptual_or_filename_candidate", "needs_review", **info)
    groups = groups_from_evidence(images, edges)
    owner = {p: group for group, paths in groups.items() for p in paths}
    for number, row in enumerate(edges, 1):
        row.update(pair_id=f"pair-{number:06d}", left_group=owner[row["left"]], right_group=owner[row["right"]])
    shared = set()
    semantic = []
    for sha, paths in exact.items():
        copies = {images[p]["dataset"]: p for p in paths if images[p]["evaluation_copy"]}
        if {"CPLID", "IDD"} <= copies.keys():
            shared.add(sha)
            a, b = copies["CPLID"], copies["IDD"]
            a_boxes = [box for box in images[a]["canonical_labels"] if box[0] == 2]
            b_boxes = [box for box in images[b]["canonical_labels"] if box[0] == 2]
            semantic.append({"sha256": sha, "source_group_id": owner[a], "cplid": a, "idd": b,
                             "defect_box_vectors_identical": a_boxes == b_boxes,
                             "all_box_vectors_identical": images[a]["canonical_labels"] == images[b]["canonical_labels"]})
    unresolved = [(e["left"], e["right"]) for e in edges if e["status"] == "needs_review"]
    code_version = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    source_hashes = {name: audited_digest(ROOT / name) for name in
                     ("scripts/group_calibration_images.py", "src/vision/source_groups.py")}
    annotation_hash = canonical_hash([[p, row["label_sha256"]] for p, row in images.items()
                                      if row["evaluation_copy"]])
    grouping_version = f"{METHOD}-{canonical_hash([groups, unresolved, source_hashes])[:16]}"
    split = freeze_split(images, groups, grouping_version=grouping_version, generated_at=args.frozen_at,
                         code_version=code_version, weight_sha256=audited_digest(args.weights),
                         annotation_version=f"{LABEL_VERSION}:{annotation_hash}",
                         unresolved_pairs=unresolved)
    for path, row in images.items():
        row["source_group_id"] = owner[path]
    write_csv(args.output / "image_source_groups.csv", [{"path": p, **{
        k: v for k, v in row.items() if k != "canonical_labels"
    }} for p, row in images.items()])
    write_json(args.output / "source_groups.json", {"grouping_version": grouping_version,
                                                   "groups": split["groups"]})
    write_csv(args.output / "duplicate_candidates.csv", edges)
    write_csv(args.output / "cplid_idd_exact_annotation_comparison.csv", semantic)
    write_json(args.output / "frozen_split.json", split)

    shortlist = sorted(
        (e for e in edges if e["left_group"] != e["right_group"] or e["method"] == "aligned_rgb_residual"),
        key=lambda e: (images[e["left"]]["dataset"] == images[e["right"]]["dataset"],
                       e["status"] != "confirmed", e.get("hash_distance_sum", 999), e["pair_id"]),
    )
    rendered = contact_sheets(root, args.output / "contact_sheets", shortlist, args.contact_limit)
    write_json(args.output / "grouping_audit.json", {
        "grouping_version": grouping_version, "source_sha256": source_hashes, "s3_lists_sha256": manifest_hashes,
        "generated_at": args.frozen_at, "roles": split["roles"], "audit_status": split["audit_status"],
        "images": len(images), "unique_bytes": len(exact), "groups": len(groups),
        "by_dataset_and_view": dict(Counter(f'{row["dataset"]}/{row["view"]}' for row in images.values())),
        "s3_manifest_counts": {name: len(paths) for name, paths in lists.items()},
        "s3_excluded_groups": sum("s3_train_or_validation_family" in r["reasons"] for r in split["groups"].values()),
        "s3_excluded_files": sum("s3_train_or_validation_family" in r["reasons"] for r in split["images"].values()),
        "possible_s3_overlap_groups": sum("possible_s3_family_needs_review" in r["reasons"]
                                         for r in split["groups"].values()),
        "historical_fbid_test_evaluation_files": sum(row["evaluation_copy"] and row["dataset"] == "FBID"
                                                    and row["historically_evaluated"] for row in images.values()),
        "smoke_image": split["images"]["FBID/yolo/images/test/000000986d.jpeg"],
        "cross_cplid_idd_identical_images": len(shared),
        "cross_cplid_idd_different_defect_vectors": sum(not r["defect_box_vectors_identical"] for r in semantic),
        "edge_counts_by_method": dict(Counter(e["method"] for e in edges)),
        "unresolved_edges_between_groups": sum(owner[a] != owner[b] for a, b in unresolved),
        "cplid_idd_unresolved_edges_between_groups": sum(
            owner[a] != owner[b] and {images[a]["dataset"], images[b]["dataset"]} == {"CPLID", "IDD"}
            for a, b in unresolved),
        "manual_reviews": 0, "rendered_pairs": rendered, "review_shortlist_pairs": len(shortlist),
        "documented_degradation_hash_retrieval": degradation_retrieval,
        "parameters": {"pixel_size": PIXELS, "hash_hamming_limits_p_d_a": HASH_LIMITS,
                       "minimum_passing_hashes": 2, "crop_boxes": CROPS, "orientations": TRANSFORMS,
                       "aligned_rgb": PIXEL_LIMITS},
        "source_provenance": "no verified per-image original-source/scene/video map in local corpus",
    })
    print(f'{len(groups)} source groups; {split["audit_status"]}: {args.output}')


if __name__ == "__main__":
    main()
