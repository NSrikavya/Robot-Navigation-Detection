"""Quick end-to-end smoke test: synthetic data, training, detection, distance, BEV.

Run this script after installation to verify the full pipeline works:

    python scripts/smoke_test.py

Expected output: a brief training log, detection results, distance labels, and
benchmark metrics – all without any external dataset or pretrained weights.
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Make sure the src package is on sys.path when running directly
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from robot_nav_detection.config import load_config
from robot_nav_detection.data.synthetic import SyntheticNavDataset
from robot_nav_detection.detection.tiny_detector import TinyNavDetector, TinyNavNet
from robot_nav_detection.detection.trainer import train_tiny_detector
from robot_nav_detection.geometry.camera import CameraModel
from robot_nav_detection.geometry.distance import DistanceEstimator
from robot_nav_detection.optimization.benchmark import (
    format_benchmark_table,
    run_optimization_comparison,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
logger = logging.getLogger("smoke_test")


def main() -> None:
    logger.info("=" * 60)
    logger.info("Robot Navigation Detection – Smoke Test")
    logger.info("=" * 60)

    # 1. Load config ------------------------------------------------------------
    config = load_config()
    logger.info("[1/5] Config loaded. Camera fx=%.1f, method=%s",
                config.camera.fx, config.distance.method)

    # 2. Train TinyNavNet for a few epochs on synthetic data --------------------
    logger.info("[2/5] Training TinyNavNet on synthetic data …")
    dataset = SyntheticNavDataset(num_samples=64, image_size=160, grid_size=10, seed=0)
    model = TinyNavNet(num_classes=3, grid_size=10)
    t0 = time.perf_counter()
    history = train_tiny_detector(
        model,
        dataset,
        epochs=3,
        batch_size=8,
        lr=1e-3,
        device=torch.device("cpu"),
    )
    elapsed = time.perf_counter() - t0
    for m in history:
        logger.info("  Epoch %d  loss=%.4f", m.epoch, m.mean_loss)
    logger.info("  Training done in %.1f s", elapsed)

    # 3. Run detection on a synthetic frame ------------------------------------
    logger.info("[3/5] Running detection on a synthetic frame …")
    import numpy as np
    image = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)

    detector = TinyNavDetector(
        class_names=config.classes.names,
        confidence_threshold=0.0,
    )
    detections = detector.predict(image)
    logger.info("  Detected %d objects", len(detections))
    for d in detections[:5]:
        logger.info("    %s  conf=%.2f  bbox=(%.0f,%.0f,%.0f,%.0f)",
                    d.class_name, d.confidence,
                    d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2)

    # 4. Distance estimation ----------------------------------------------------
    logger.info("[4/5] Estimating distances …")
    estimator = DistanceEstimator.from_config(config)
    estimates = estimator.estimate_batch(detections[:5])
    for est in estimates:
        label = est.format_label(config.classes.display_names)
        logger.info("  %s  (method=%s, bev_z=%.1fm)",
                    label, est.method, est.bev_z_m or 0.0)

    # 5. Edge optimization benchmark -------------------------------------------
    logger.info("[5/5] Running edge optimization benchmark …")
    results = run_optimization_comparison(
        model,
        input_shape=(1, 3, 160, 160),
        devices=["cpu"],
        pruning_amount=0.30,
        warmup=3,
        runs=10,
    )
    table = format_benchmark_table(results)
    print("\n" + table + "\n")

    logger.info("Smoke test PASSED. All %d benchmark variants measured.", len(results))


if __name__ == "__main__":
    main()
