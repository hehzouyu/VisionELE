"""Run the existing detector once per selected input and save an offline cache."""
from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.integration.detection_cache import CachedFrame, DetectionCache, observation_id
from src.integration.schema import DetectionEvent
from src.vision.detector import Detector, DetectorConfig

IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def video_frames(path: Path, fps: float):
    import av

    with av.open(str(path)) as container:
        origin = None
        sample_slot = 0
        previous_time = None
        for index, frame in enumerate(container.decode(video=0)):
            timestamp = frame.time
            if timestamp is None or (previous_time is not None and timestamp < previous_time):
                raise ValueError(f"missing or decreasing presentation timestamp at frame {index}")
            previous_time = timestamp
            if origin is None:
                origin = timestamp
            elapsed_slots = (timestamp - origin) * fps + 1e-9
            if elapsed_slots >= sample_slot:
                yield index, timestamp, frame.to_ndarray(format="bgr24")
                sample_slot = int(elapsed_slots) + 1
        if previous_time is None:
            raise ValueError(f"no video frames decoded: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("real_image", "real_video"), required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--input", type=Path, required=True, help="Image, image directory or video file")
    parser.add_argument("--media-root", type=Path, help="Base for dataset-relative media IDs")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.05)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--max-det", type=int, default=100)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--fps", type=float, default=3)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    if (not args.dataset.strip() or not args.weights.is_file()
            or not 0 <= args.conf <= 1 or not 0 <= args.iou <= 1
            or args.imgsz <= 0 or args.max_det <= 0):
        parser.error("check dataset, local weights and inference parameters")
    source = args.input.resolve()
    if args.source == "real_video":
        if not source.is_file() or not 2 <= args.fps <= 5:
            parser.error("video requires a local file and --fps between 2 and 5")
        paths = [source]
    else:
        paths = sorted(source.rglob("*")) if source.is_dir() else [source]
        paths = [p for p in paths if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES]
    if not paths:
        parser.error("no supported inputs found")
    media_root = (args.media_root or (source if source.is_dir() else source.parent)).resolve()
    try:
        inputs = {p.resolve().relative_to(media_root).as_posix(): p.resolve() for p in paths}
    except ValueError:
        parser.error("all inputs must be below --media-root")

    cfg = DetectorConfig(weights=str(args.weights.resolve()), imgsz=args.imgsz, conf=args.conf,
                         iou=args.iou, max_det=args.max_det, device=args.device)
    params = asdict(cfg)
    params.pop("weights")
    params["ultralytics"] = version("ultralytics")
    params["torch"] = version("torch")
    if args.source == "real_video":
        params.update(target_fps=args.fps, av=version("av"), video_stream=0)
    implementation = (
        Path(__file__).resolve(), ROOT / "src/vision/detector.py",
        ROOT / "src/integration/detection_cache.py", ROOT / "src/integration/schema.py",
    )
    params["source_sha256"] = {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in implementation}
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    weight_hash = sha256_file(args.weights)
    detector = Detector(cfg)
    frames = []
    for media_id, path in inputs.items():
        digest = sha256_file(path)
        observations = video_frames(path, args.fps) if args.source == "real_video" else [(0, None, path)]
        for index, timestamp, image in observations:
            event = DetectionEvent(
                observation_id(args.source, args.dataset, media_id, index),
                index, None, detector.detect(image), timestamp,
            )
            frames.append(CachedFrame(media_id, event, media_sha256=digest))
    output = DetectionCache(
        args.source, args.dataset, revision, params, frames,
        {"id": args.weights.parent.parent.name + "/" + args.weights.name, "sha256": weight_hash},
    ).save(args.output)
    print(f"{len(frames)} frames, {sum(len(f.event.detections) for f in frames)} detections -> {output}")


if __name__ == "__main__":
    main()
