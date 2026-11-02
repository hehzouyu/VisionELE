"""ROI 放大诊断：把缺陷框裁出来放大，同一检测器还能不能认出它？

两级检测（先检整串 → ROI 里再检缺陷）能不能赚，取决于缺陷漏检是「分辨率不够」
还是「上下文没了就认不出」。本脚本对每个 GT 缺陷框做三种裁法，比较同类最高置信度：

    cfg A: margin 0.5, scale 2.0   紧裁 + 放大 2 倍（两级方案的典型做法）
    cfg B: margin 1.0, scale 1.0   松裁（3 倍框宽）不放大
    cfg C: margin 2.0, scale 1.0   很松裁（5 倍框宽，保留整串上下文）

指标：每个 GT 框在「整图」与三种裁图里的同类最高置信度，及 conf>=0.10/0.25/0.50 的召回。

用法：
    python scripts/roi_upscale_probe.py --weights ../results/runs/real_degmix_b64_s1/weights/best.pt \
        --data-yaml ../训练样本/FBID/yolo/data.yaml --split test --device 0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = {0: "normal", 1: "flashover", 2: "broken"}
DEFECT_IDS = {1, 2}
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
CONF_LEVELS = (0.10, 0.25, 0.50)
CONFIGS = (
    {"name": "紧裁+2x", "margin": 0.5, "scale": 2.0},
    {"name": "松裁3x", "margin": 1.0, "scale": 1.0},
    {"name": "很松裁5x", "margin": 2.0, "scale": 1.0},
)


def iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def load_gt(path: Path, w: int, h: int):
    out = []
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        p = line.split()
        if len(p) != 5:
            continue
        c = int(p[0])
        cx, cy, bw, bh = map(float, p[1:])
        out.append((c, (cx * w - bw * w / 2, cy * h - bh * h / 2,
                        cx * w + bw * w / 2, cy * h + bh * h / 2)))
    return out


def best_conf(result, box, cls: int) -> float:
    if result.boxes is None or not len(result.boxes):
        return 0.0
    xy = result.boxes.xyxy.cpu().numpy()
    cl = result.boxes.cls.cpu().numpy()
    cf = result.boxes.conf.cpu().numpy()
    best = 0.0
    for c, b, s in zip(cl, xy, cf):
        if int(c) != cls:
            continue
        if iou(tuple(map(float, b)), box) >= 0.5:
            best = max(best, float(s))
    return best


def crop_box(box, W, H, margin: float):
    bw, bh = box[2] - box[0], box[3] - box[1]
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    sw, sh = bw * (1 + 2 * margin), bh * (1 + 2 * margin)
    x1, y1 = max(0.0, cx - sw / 2), max(0.0, cy - sh / 2)
    x2, y2 = min(float(W), cx + sw / 2), min(float(H), cy + sh / 2)
    return x1, y1, x2, y2


def resolve(rel: str) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()


def main() -> None:
    ap = argparse.ArgumentParser(description="ROI 裁图（幅度×放大）对缺陷召回的影响")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data-yaml", default="../训练样本/FBID/yolo/data.yaml")
    ap.add_argument("--split", default="test")
    ap.add_argument("--device", default="0")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.10, help="推理下限，召回按 0.10/0.25/0.50 分别统计")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--out", default="../results/benchmarks/roi_probe.json")
    args = ap.parse_args()

    from ultralytics import YOLO

    data = yaml.safe_load(resolve(args.data_yaml).read_text(encoding="utf-8"))
    root = Path(data["path"])
    if not root.is_absolute():
        root = (PROJECT_ROOT / root).resolve()
    img_dir = (root / data[args.split]).resolve()
    lbl_dir = Path(str(img_dir).replace("images", "labels"))

    model = YOLO(str(resolve(args.weights)))
    kw = dict(imgsz=args.imgsz, conf=args.conf, iou=0.45, verbose=False, device=args.device)

    items = []
    for p in sorted(img_dir.iterdir()):
        if p.suffix.lower() not in IMG_EXT:
            continue
        im = Image.open(p).convert("RGB")
        W, H = im.size
        defects = [(c, b) for c, b in load_gt(lbl_dir / (p.stem + ".txt"), W, H) if c in DEFECT_IDS]
        if defects:
            items.append((p.stem, W, H, defects, im))
    n_gt = sum(len(i[3]) for i in items)
    print(f"[probe] 含缺陷图 {len(items)} 张 / GT 缺陷框 {n_gt} 个")

    # 整图
    full_conf: dict[tuple, float] = {}
    for i in range(0, len(items), args.batch):
        chunk = items[i:i + args.batch]
        res = model.predict([np.asarray(c[4]) for c in chunk], **kw)
        for (stem, W, H, defects, im), r in zip(chunk, res):
            for cls, box in defects:
                full_conf[(stem, tuple(round(v, 2) for v in box), cls)] = best_conf(r, box, cls)

    # 三种裁法
    report = {"weights": str(resolve(args.weights)), "split": args.split, "imgsz": args.imgsz,
              "n_gt": n_gt, "baseline_full": {}, "crops": {}}
    for cls_id, cls_name in CLASS_NAMES.items():
        if cls_id not in DEFECT_IDS:
            continue
        vals = [v for (stem, box, c), v in full_conf.items() if c == cls_id]
        if not vals:
            continue
        report["baseline_full"][cls_name] = {
            "n": len(vals),
            "mean_conf": round(float(np.mean(vals)), 3),
            "median_conf": round(float(np.median(vals)), 3),
            **{f"recall@{t}": round(float(np.mean(np.array(vals) >= t)), 4) for t in CONF_LEVELS},
        }

    for cfg in CONFIGS:
        crops, metas = [], []
        for stem, W, H, defects, im in items:
            for cls, box in defects:
                x1, y1, x2, y2 = crop_box(box, W, H, cfg["margin"])
                if x2 - x1 < 24 or y2 - y1 < 24:
                    continue
                c = im.crop((int(x1), int(y1), int(np.ceil(x2)), int(np.ceil(y2))))
                if cfg["scale"] != 1.0:
                    c = c.resize((int(c.width * cfg["scale"]), int(c.height * cfg["scale"])), Image.BICUBIC)
                crops.append(np.asarray(c))
                metas.append((stem, tuple(round(v, 2) for v in box), cls, x1, y1, box))
        conf_map: dict[tuple, float] = {}
        for i in range(0, len(crops), args.batch):
            res = model.predict(crops[i:i + args.batch], **kw)
            for (stem, box_key, cls, x1, y1, box), r in zip(metas[i:i + args.batch], res):
                # 裁图坐标 → 原图坐标
                if r.boxes is None or not len(r.boxes):
                    conf_map[(stem, box_key, cls)] = 0.0
                    continue
                xy = r.boxes.xyxy.cpu().numpy()
                cl = r.boxes.cls.cpu().numpy()
                cf = r.boxes.conf.cpu().numpy()
                best = 0.0
                for c_, b_, s_ in zip(cl, xy, cf):
                    if int(c_) != cls:
                        continue
                    mapped = (b_[0] / cfg["scale"] + x1, b_[1] / cfg["scale"] + y1,
                              b_[2] / cfg["scale"] + x1, b_[3] / cfg["scale"] + y1)
                    if iou(mapped, box) >= 0.5:
                        best = max(best, float(s_))
                conf_map[(stem, box_key, cls)] = best
        section = {}
        for cls_id, cls_name in CLASS_NAMES.items():
            if cls_id not in DEFECT_IDS:
                continue
            vals = [conf_map.get((stem, box, c), 0.0) for (stem, box, c) in full_conf if c == cls_id]
            if not vals:
                continue
            arr = np.asarray(vals)
            section[cls_name] = {
                "n": len(vals),
                "mean_conf": round(float(arr.mean()), 3),
                "median_conf": round(float(np.median(arr)), 3),
                **{f"recall@{t}": round(float(np.mean(arr >= t)), 4) for t in CONF_LEVELS},
            }
        report["crops"][f"{cfg['name']} (margin={cfg['margin']}, scale={cfg['scale']})"] = section
        print(f"[probe] {cfg['name']} 完成")

    out = resolve(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
