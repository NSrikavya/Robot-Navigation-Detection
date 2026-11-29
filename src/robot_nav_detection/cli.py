"""Command line entry point for training, inference, and edge benchmarking."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from robot_nav_detection.config import AppConfig, load_config
from robot_nav_detection.detection.backends import create_detector
from robot_nav_detection.detection.base import ObjectDetector
from robot_nav_detection.geometry.distance import DistanceEstimator
from robot_nav_detection.optimization.benchmark import (
    format_benchmark_table,
    run_optimization_comparison,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="robot-nav", description="Navigation object detection and distance estimation"
    )
    parser.add_argument("--config", default="configs/default.yaml", help="YAML configuration")
    commands = parser.add_subparsers(dest="command", required=True)

    infer = commands.add_parser("infer", help="Run detection and annotate an image or video")
    infer.add_argument("source", help="Image/video path or camera index")
    infer.add_argument("--output", default="outputs/annotated.mp4", help="Output image/video path")

    train = commands.add_parser("train", help="Fine-tune a pretrained YOLO model")
    train.add_argument("--data", required=True, help="YOLO dataset YAML")
    train.add_argument("--epochs", type=int, default=50)
    train.add_argument("--imgsz", type=int, default=640)
    train.add_argument("--batch", type=int, default=16)
    train.add_argument("--project", default="runs/detect")

    benchmark = commands.add_parser("benchmark", help="Compare baseline and optimized model FPS")
    benchmark.add_argument("--runs", type=int, default=None)
    benchmark.add_argument("--warmup", type=int, default=None)
    benchmark.add_argument("--output", default="outputs/benchmark.md")
    return parser


def _read_rgb(path: Path) -> np.ndarray:
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("Image inference requires Pillow.") from exc
    return np.asarray(Image.open(path).convert("RGB"))


def _annotate(
    frame: np.ndarray,
    detector: ObjectDetector,
    estimator: DistanceEstimator,
    config: AppConfig,
) -> np.ndarray:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("Inference annotation requires OpenCV. Install with `pip install -e .[vision]`.") from exc
    start = time.perf_counter()
    detections = detector.predict(frame)
    estimates = estimator.estimate_batch(detections)
    output = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    for estimate in estimates:
        box = estimate.detection.bbox
        p1, p2 = (round(box.x1), round(box.y1)), (round(box.x2), round(box.y2))
        cv2.rectangle(output, p1, p2, (0, 220, 70), 2)
        label = estimate.format_label(config.classes.display_names)
        cv2.putText(output, label, (p1[0], max(20, p1[1] - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 220, 70), 2, cv2.LINE_AA)
    elapsed = (time.perf_counter() - start) * 1000
    cv2.putText(output, f"{1000 / elapsed:.1f} FPS", (12, 28), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return output


def _infer(source: str, output: str, config_path: str) -> None:
    config = load_config(config_path)
    detector = create_detector(config)
    estimator = DistanceEstimator.from_config(config)
    source_path = Path(source)
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if source.isdigit():
        _infer_video(int(source), output_path, detector, estimator, config)
    elif source_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
        frame = _read_rgb(source_path)
        annotated = _annotate(frame, detector, estimator, config)
        import cv2

        cv2.imwrite(str(output_path), annotated)
        print(f"Saved annotated image: {output_path}")
    else:
        _infer_video(str(source_path), output_path, detector, estimator, config)


def _infer_video(
    source: int | str,
    output: Path,
    detector: ObjectDetector,
    estimator: DistanceEstimator,
    config: AppConfig,
) -> None:
    import cv2

    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")
    writer = None
    try:
        while True:
            ok, bgr = capture.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            annotated = _annotate(rgb, detector, estimator, config)
            if writer is None:
                h, w = annotated.shape[:2]
                fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
                writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            writer.write(annotated)
    finally:
        capture.release()
        if writer is not None:
            writer.release()
    print(f"Saved annotated video: {output}")


def _train(args: argparse.Namespace, config_path: str) -> None:
    config = load_config(config_path)
    if config.detector.backend != "ultralytics":
        raise ValueError("The train command uses Ultralytics; set detector.backend: ultralytics in config.")
    detector = create_detector(config)
    if not hasattr(detector, "fine_tune"):
        raise TypeError("Configured detector does not support fine-tuning.")
    detector.fine_tune(args.data, args.epochs, args.imgsz, args.batch, args.project)


def _benchmark(args: argparse.Namespace, config_path: str) -> None:
    config = load_config(config_path)
    detector = create_detector(config)
    module = detector.get_torch_module()
    if module is None:
        raise ValueError("Benchmarking requires a PyTorch-backed detector.")
    runs = args.runs or config.optimization.benchmark_runs
    warmup = config.optimization.benchmark_warmup if args.warmup is None else args.warmup
    results = run_optimization_comparison(
        module,
        input_shape=(1, 3, *config.detector.input_size),
        pruning_amount=config.optimization.pruning_amount,
        warmup=warmup,
        runs=runs,
    )
    table = format_benchmark_table(results)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("# Edge benchmark\n\n" + table + "\n", encoding="utf-8")
    print(table)
    print(f"Saved results: {output}")


def main() -> None:
    args = _parser().parse_args()
    try:
        if args.command == "infer":
            _infer(args.source, args.output, args.config)
        elif args.command == "train":
            _train(args, args.config)
        elif args.command == "benchmark":
            _benchmark(args, args.config)
    except (ImportError, RuntimeError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc


if __name__ == "__main__":
    main()
