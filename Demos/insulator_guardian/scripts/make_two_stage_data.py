"""两级检测的数据准备：一级只找绝缘子串，二级在裁图里找缺陷。

一级（insA）：只用 class 2（insulator）框，重映射成单类 0。
二级（stgB）：把每张图里的每根绝缘子串裁出来（带 margin），缺陷框换算到裁图坐标，
            类别 0=flashover、1=broken；没有缺陷的裁图也保留，用来压误检。

用法：
    python scripts/make_two_stage_data.py --src ../训练样本/FBID/yolo --dst ../训练样本/TWO
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INS_CLASS = 2            # FBID: 0 pollution_flashover, 1 broken, 2 insulator
DEFECT_MAP = {0: 0, 1: 1}   # flashover -> 0, broken -> 1
MARGIN = 0.10


def read_label(path: Path) -> list[tuple[int, float, float, float, float]]:
    out = []
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        c, cx, cy, w, h = parts
        out.append((int(c), float(cx), float(cy), float(w), float(h)))
    return out


def write_label(path: Path, rows: list[tuple[int, float, float, float, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n" for c, cx, cy, w, h in rows),
        encoding="utf-8",
    )


def prepare_split(src: Path, dst: Path, split: str, stats: dict) -> None:
    img_dir = src / "images" / split
    lbl_dir = src / "labels" / split
    a_img = dst / "insA" / "images" / split
    a_lbl = dst / "insA" / "labels" / split
    b_img = dst / "stgB" / "images" / split
    b_lbl = dst / "stgB" / "labels" / split
    for d in (a_img, a_lbl, b_img, b_lbl):
        d.mkdir(parents=True, exist_ok=True)

    n_img = n_ins = n_crop = n_neg = 0
    for img_path in sorted(img_dir.glob("*")):
        if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
            continue
        rows = read_label(lbl_dir / (img_path.stem + ".txt"))
        ins = [r for r in rows if r[0] == INS_CLASS]
        if not ins:
            continue
        n_img += 1
        # 一级：整图 + 绝缘子框
        shutil.copy2(img_path, a_img / img_path.name)
        write_label(a_lbl / (img_path.stem + ".txt"), [(0, cx, cy, w, h) for _, cx, cy, w, h in ins])
        n_ins += len(ins)

        # 二级：按每根绝缘子裁图
        try:
            with Image.open(img_path) as im:
                W, H = im.size
                im = im.convert("RGB")
                for k, (_, cx, cy, bw, bh) in enumerate(ins):
                    x1 = max(0, int((cx - bw / 2 - MARGIN * bw) * W))
                    y1 = max(0, int((cy - bh / 2 - MARGIN * bh) * H))
                    x2 = min(W, int((cx + bw / 2 + MARGIN * bw) * W))
                    y2 = min(H, int((cy + bh / 2 + MARGIN * bh) * H))
                    if x2 - x1 < 32 or y2 - y1 < 32:
                        continue
                    crop = im.crop((x1, y1, x2, y2))
                    cw, ch = crop.size
                    stem = f"{img_path.stem}_k{k}"
                    crop.save(b_img / f"{stem}.jpg", quality=95)
                    inner = []
                    for cls, dcx, dcy, dw, dh in rows:
                        if cls not in DEFECT_MAP:
                            continue
                        gx, gy = dcx * W, dcy * H
                        gw, gh = dw * W, dh * H
                        if not (x1 <= gx - gw / 2 and gx + gw / 2 <= x2 and y1 <= gy - gh / 2 and gy + gh / 2 <= y2):
                            continue
                        inner.append(
                            (
                                DEFECT_MAP[cls],
                                (gx - x1) / cw,
                                (gy - y1) / ch,
                                gw / cw,
                                gh / ch,
                            )
                        )
                    write_label(b_lbl / f"{stem}.txt", inner)
                    n_crop += 1
                    if not inner:
                        n_neg += 1
        except OSError:
            continue

    stats[split] = {"images_with_insulator": n_img, "insulator_boxes": n_ins,
                    "crops": n_crop, "crops_without_defect": n_neg}


def write_yaml(path: Path, root: Path, names: list[str]) -> None:
    lines = [f"path: {root.as_posix()}", "train: images/train", "val: images/val", "names:"]
    lines += [f"  {i}: {n}" for i, n in enumerate(names)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="准备两级检测数据（一级绝缘子 / 二级缺陷裁图）")
    ap.add_argument("--src", default="../训练样本/FBID/yolo")
    ap.add_argument("--dst", default="../训练样本/TWO")
    ap.add_argument("--splits", default="train,val")
    args = ap.parse_args()

    src = (PROJECT_ROOT / args.src).resolve() if not Path(args.src).is_absolute() else Path(args.src)
    dst = (PROJECT_ROOT / args.dst).resolve() if not Path(args.dst).is_absolute() else Path(args.dst)

    stats: dict = {}
    for split in args.splits.split(","):
        prepare_split(src, dst, split.strip(), stats)

    write_yaml(dst / "data_insA.yaml", dst / "insA", ["insulator"])
    write_yaml(dst / "data_stgB.yaml", dst / "stgB", ["flashover", "broken"])
    (dst / "two_stage_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
