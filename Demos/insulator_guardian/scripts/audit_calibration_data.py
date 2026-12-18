"""Inventory the local VisionELE data and flag calibration split conflicts."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
from itertools import combinations
import json
from pathlib import Path
import re


def audited_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def audit(root: Path) -> dict:
    counts, hashes, families = {}, {}, {}
    for dataset, roles in {"FBID": ("train", "val", "test"),
                           "CPLID": ("val",), "IDD": ("val",)}.items():
        for role in roles:
            name = f"{dataset}/{role}"
            base = root / dataset / "yolo"
            paths = sorted(p for p in (base / "images" / role).iterdir() if p.is_file())
            boxes = Counter()
            hashes[name] = defaultdict(list)
            if dataset == "FBID":
                families[role] = defaultdict(list)
            for path in paths:
                labels = base / "labels" / role / f"{path.stem}.txt"
                boxes.update(int(line.split()[0]) for line in labels.read_text(encoding="utf-8").splitlines()
                             if line.strip())
                hashes[name][audited_digest(path)].append(path.name)
                if dataset == "FBID":
                    match = re.fullmatch(r"(\d+)[a-zA-Z]?", path.stem)
                    if match:
                        families[role][match[1]].append(path.name)
            counts[name] = {"images": len(paths), "boxes_by_class_id": dict(sorted(boxes.items()))}
    exact = []
    for a, b in combinations(hashes, 2):
        common = sorted(hashes[a].keys() & hashes[b].keys())
        exact.append({"left": a, "right": b, "shared_sha256_count": len(common),
                      "matches": [{"sha256": h, "left_files": hashes[a][h], "right_files": hashes[b][h]}
                                  for h in common]})
    fb_groups = []
    for a, b in combinations(families, 2):
        common = sorted(families[a].keys() & families[b].keys())
        fb_groups.append({"left": a, "right": b, "shared_numeric_stem_count": len(common),
                          "matches": [{"stem": k, "left_files": families[a][k], "right_files": families[b][k]}
                                      for k in common]})
    s3 = {}
    for name in ("train_orig", "train_deg", "train_mix", "val", "test", "test_deg"):
        path = root / "DEG" / f"{name}.txt"
        entries = [s for s in path.read_text(encoding="utf-8-sig").splitlines() if s.strip()]
        s3[name] = {"entries": len(entries), "manifest_sha256": audited_digest(path)}
    return {"audit_status": "blocked", "dataset_split_inventory": counts, "s3_lists": s3,
            "exact_cross_split_overlaps": exact, "fbid_candidate_source_family_overlaps": fb_groups,
            "verified_experiment_frames": {"calibration": 0, "validation": 0, "test": 0},
            "blockers": [
                "FBID contains transformed variants across historical splits and lacks verified scene groups",
                "CPLID and IDD share images; the local sets lack verified source/scene/augmentation groups",
                "historical evaluation pools do not establish a fresh, documented final holdout",
            ]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = audit(args.data_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    print(f"{summary['audit_status']}: {args.output}")


if __name__ == "__main__":
    main()
