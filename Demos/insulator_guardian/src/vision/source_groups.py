"""Image-family evidence and deterministic, fail-closed split assignment."""
from __future__ import annotations

from collections import defaultdict
import hashlib

import numpy as np
from PIL import Image

from .confidence_calibration import canonical_hash

ROLES = ("calibration", "internal_validation", "final_test")
HASH_LIMITS = (9, 10, 9)
PIXELS = 96
CROPS = ((0.1, 0.1, 0.9, 0.9), (0, 0, 0.8, 0.8), (0.2, 0, 1, 0.8),
         (0, 0.2, 0.8, 1), (0.2, 0.2, 1, 1))
TRANSFORMS = ("identity", "r90", "r180", "r270", "flip_h", "flip_h_r90", "flip_v", "flip_h_r270")
PIXEL_LIMITS = {"mae": 0.35, "p99": 3.0, "min_gray_std": 12.0, "log_aspect_ratio": 0.035}


def orientations(array):
    return tuple(np.rot90(a, k) for a in (array, np.fliplr(array)) for k in range(4))


def perceptual_hashes(gray: np.ndarray) -> np.ndarray:
    """Return pHash, dHash and aHash as 64-bit bitsets."""
    import cv2

    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    low = cv2.dct(small.astype(np.float32))[:8, :8].ravel()
    resized = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    tiny = cv2.resize(gray, (8, 8), interpolation=cv2.INTER_AREA)
    bits = (low > np.median(low[1:]), resized[:, 1:] > resized[:, :-1], tiny > np.mean(tiny))
    return np.frombuffer(b"".join(np.packbits(bit.ravel()).tobytes() for bit in bits), dtype="<u8")


def image_features(image: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    import cv2

    rgb = np.array(image.resize((PIXELS, PIXELS), Image.Resampling.LANCZOS))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    views = [gray]
    for x1, y1, x2, y2 in CROPS:
        views.append(gray[round(y1 * PIXELS):round(y2 * PIXELS), round(x1 * PIXELS):round(x2 * PIXELS)])
    return rgb, np.array([[perceptual_hashes(v) for v in orientations(view)] for view in views])


def pixel_key(rgb: np.ndarray) -> str:
    return min(hashlib.sha256(view.tobytes()).hexdigest() for view in orientations(rgb))


def hash_candidates(features: np.ndarray) -> dict[tuple[int, int], tuple]:
    """Compare full views against rotated/flipped full and crop views in bounded batches."""
    result = {}
    popcount = getattr(np, "bitwise_count", None)
    lookup = np.array([value.bit_count() for value in range(256)], dtype=np.uint8)
    full = features[:, 0, 0, :]
    for crop in range(features.shape[1]):
        for transform in range(features.shape[2]):
            target = features[:, crop, transform, :]
            for start in range(0, len(full), 96):
                difference = full[start:start + 96, None, :] ^ target[None, :, :]
                distances = (popcount(difference) if popcount is not None else
                             lookup[difference.view(np.uint8)].reshape(*difference.shape, 8).sum(axis=-1))
                rows, cols = np.where(((distances <= HASH_LIMITS).sum(axis=2) >= 2))
                for row, col in zip(rows, cols):
                    left, right = start + int(row), int(col)
                    if left == right or (crop == 0 and left > right):
                        continue
                    d = tuple(int(v) for v in distances[row, col])
                    key = tuple(sorted((left, right)))
                    candidate = (sum(d), crop, transform, left, right, *d)
                    if key not in result or candidate < result[key]:
                        result[key] = candidate
    return result


def aligned_pixels(left: np.ndarray, right: np.ndarray, size_a, size_b) -> dict | None:
    import cv2

    if min(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY).std() for x in (left, right)) < PIXEL_LIMITS["min_gray_std"]:
        return None
    best = None
    a = left.astype(np.int16)
    for index, view in enumerate(orientations(right)):
        w, h = size_b if index % 2 == 0 else size_b[::-1]
        ratio = abs(np.log((size_a[0] / size_a[1]) / (w / h)))
        if ratio > PIXEL_LIMITS["log_aspect_ratio"]:
            continue
        diff = np.abs(a - view.astype(np.int16))
        mae = float(diff.mean())
        if mae <= PIXEL_LIMITS["mae"]:
            p99 = float(np.quantile(diff, 0.99))
            if p99 <= PIXEL_LIMITS["p99"]:
                row = (mae, p99, index)
                if best is None or row < best:
                    best = row
    if best is None:
        return None
    return {"pixel_mae": best[0], "pixel_p99": best[1], "pixel_transform": TRANSFORMS[best[2]]}


def groups_from_evidence(images: dict, edges: list[dict]) -> dict:
    parent = {name: name for name in images}

    def find(name):
        while parent[name] != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name

    for edge in edges:
        if edge["status"] == "confirmed":
            first, second = sorted((find(edge["left"]), find(edge["right"])))
            parent[second] = first
    official = {}
    for path, image in sorted(images.items()):
        if image.get("source_status") != "confirmed":
            continue
        for field in ("original_image_id", "scene_id", "video_id"):
            if image.get(field):
                key = (field, image[field])
                first, second = sorted((find(path), find(official.setdefault(key, path))))
                parent[second] = first
    by_root = defaultdict(list)
    for name in sorted(images):
        by_root[find(name)].append(name)
    output = {}
    for paths in by_root.values():
        group = "src-" + canonical_hash(sorted({images[path]["sha256"] for path in paths}))[:24]
        if group in output:
            raise ValueError("identical file identities must be grouped together")
        output[group] = paths
    return dict(sorted(output.items()))


def freeze_split(images: dict, groups: dict, *, grouping_version: str, generated_at: str,
                 code_version: str, weight_sha256: str, annotation_version: str,
                 unresolved_pairs: list[tuple[str, str]], seed: str = "visionele-stage3-v1") -> dict:
    owner = {path: group for group, paths in groups.items() for path in paths}
    if set(owner) != set(images) or sum(map(len, groups.values())) != len(images):
        raise ValueError("each image must belong to exactly one source group")
    hashes = {}
    for path, image in images.items():
        if hashes.setdefault(image["sha256"], owner[path]) != owner[path]:
            raise ValueError(f"duplicate content appears in multiple source groups: {path}")
    excluded = {group for group, paths in groups.items()
                if any(images[p]["s3_role"] in {"train", "validation"} for p in paths)}
    pending = {owner[p] for left, right in unresolved_pairs if owner[left] != owner[right] for p in (left, right)}
    possible_leak = {owner[right] for left, right in unresolved_pairs if owner[left] in excluded}
    possible_leak |= {owner[left] for left, right in unresolved_pairs if owner[right] in excluded}
    group_rows = {}
    image_rows = {}
    for group, paths in sorted(groups.items()):
        selected = [p for p in paths if images[p]["evaluation_copy"]]
        reasons = []
        if group in excluded:
            reasons.append("s3_train_or_validation_family")
        if group in possible_leak and group not in excluded:
            reasons.append("possible_s3_family_needs_review")
        if group in pending:
            reasons.append("unresolved_family_edges")
        if not selected:
            reasons.append("no_evaluation_copy")
        if any(images[p]["source_status"] != "confirmed" or not images[p].get("scene_id")
               for p in selected):
            reasons.append("source_or_scene_needs_review")
        if any(images[p]["annotation_status"] != "verified" for p in selected):
            reasons.append("annotation_semantics_unverified")
        if any(images[p]["historically_evaluated"] for p in paths):
            reasons.append("historically_evaluated")
        role = None
        if not reasons:
            slot = int(canonical_hash([seed, group])[:8], 16) % 100
            role = ROLES[0 if slot < 60 else (1 if slot < 80 else 2)]
        review_needed = group in pending or any(images[p]["source_status"] != "confirmed" for p in (selected or paths))
        group_rows[group] = {"role": role, "reasons": reasons, "members": paths,
                             "source_status": "needs_review" if review_needed else "confirmed"}
        for path in paths:
            image_rows[path] = {"source_group_id": group, "role": role if path in selected else None,
                                "sha256": images[path]["sha256"], "dataset": images[path]["dataset"],
                                "source_status": images[path]["source_status"],
                                "scene_id": images[path].get("scene_id"),
                                "video_id": images[path].get("video_id"),
                                "historically_evaluated": images[path]["historically_evaluated"],
                                "reasons": reasons if path in selected else [*reasons, "inventory_copy_only"]}
    roles = {}
    for role in ROLES:
        chosen = [path for path, row in image_rows.items() if row["role"] == role]
        sources = [images[path] for path in chosen]
        roles[role] = {
            "status": "candidate" if chosen else "data_gap",
            "images": len(chosen), "groups": len({owner[p] for p in chosen}),
            "classes": sorted({c for row in sources for c in row["classes"]}),
            "truth_boxes": sum(row["truth_boxes"] for row in sources),
            "datasets": sorted({row["dataset"] for row in sources}),
            "scenes": len({row["scene_id"] for row in sources}),
            "videos": len({row["video_id"] for row in sources if row.get("video_id")}),
            "historically_evaluated_images": sum(row["historically_evaluated"] for row in sources),
        }
    result = {"version": 1, "grouping_version": grouping_version, "generated_at": generated_at,
              "code_version": code_version, "annotation_version": annotation_version,
              "weight_sha256": weight_sha256, "seed": seed, "roles": roles,
              "audit_status": "candidate" if all(roles[r]["images"] for r in ROLES[:2]) else "blocked",
              "groups": group_rows, "images": image_rows}
    validate_frozen_split(result)
    return result


def validate_frozen_split(split: dict) -> None:
    roles_by_key = {}
    for path, row in split["images"].items():
        role = row["role"]
        if role is None:
            continue
        group = row["source_group_id"]
        assigned = split["groups"][group]
        if (role not in ROLES or assigned["role"] != role or path not in assigned["members"]
                or row["source_status"] != "confirmed" or not row.get("scene_id")
                or row["reasons"] or assigned["reasons"] or assigned["source_status"] != "confirmed"
                or row["historically_evaluated"] or split["roles"][role]["status"] == "data_gap"):
            raise ValueError(f"ineligible frozen split member: {path}")
        keys = [("group", group), ("sha256", row["sha256"]), ("scene", row["scene_id"])]
        if row.get("video_id"):
            keys.append(("video", row["video_id"]))
        for key in keys:
            if roles_by_key.setdefault(key, role) != role:
                raise ValueError(f"{key[0]} crosses frozen split: {path}")
