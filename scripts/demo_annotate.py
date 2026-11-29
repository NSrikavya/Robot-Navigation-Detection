"""Generate annotated demo images using synthetic frames (no real camera needed).

Produces:
  outputs/demo_annotated.jpg  – detection boxes + distance labels
  outputs/demo_bev.jpg        – Bird's-Eye View projection of the same frame

Usage
-----
    python scripts/demo_annotate.py [--output outputs]
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
logger = logging.getLogger("demo_annotate")

import numpy as np

from robot_nav_detection.config import load_config
from robot_nav_detection.data.synthetic import SyntheticNavDataset
from robot_nav_detection.detection.tiny_detector import TinyNavDetector
from robot_nav_detection.geometry.camera import CameraModel
from robot_nav_detection.geometry.distance import DistanceEstimator
from robot_nav_detection.geometry.homography import BirdEyeViewTransform


CLASS_COLOURS = {
    "cone": (0, 165, 255),       # orange  (BGR)
    "barrier": (0, 220, 220),    # yellow  (BGR)
    "stop_sign": (0, 0, 220),    # red     (BGR)
}


def annotate_frame(
    image_bgr: np.ndarray,
    estimates,
    display_names: dict,
) -> np.ndarray:
    try:
        import cv2
    except ImportError:
        logger.warning("OpenCV not available – skipping visual annotation.")
        return image_bgr

    for est in estimates:
        box = est.detection.bbox
        label = est.format_label(display_names)
        colour = CLASS_COLOURS.get(est.detection.class_name, (200, 200, 200))
        p1 = (round(box.x1), round(box.y1))
        p2 = (round(box.x2), round(box.y2))
        cv2.rectangle(image_bgr, p1, p2, colour, 2)
        cv2.putText(
            image_bgr, label,
            (p1[0], max(18, p1[1] - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6, colour, 2, cv2.LINE_AA,
        )
        # Dot at bottom-centre (ground contact proxy)
        bx, by = int(box.bottom_center[0]), int(box.bottom_center[1])
        cv2.circle(image_bgr, (bx, by), 4, colour, -1)

    return image_bgr


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Demo annotator")
    parser.add_argument("--output", default="outputs")
    parser.add_argument("--conf", type=float, default=0.0,
                        help="Confidence threshold (0.0 for untrained tiny model)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    config = load_config()
    detector = TinyNavDetector(
        class_names=config.classes.names,
        confidence_threshold=args.conf,
    )
    estimator = DistanceEstimator.from_config(config)
    camera = CameraModel(config.camera)
    bev_transform = BirdEyeViewTransform.from_camera_model(
        camera, bev_size=(400, 400), x_range_m=(-10.0, 10.0), z_range_m=(2.0, 25.0)
    )

    # Generate a synthetic frame with visible coloured objects
    ds = SyntheticNavDataset(num_samples=1, image_size=720, seed=7)
    rgb = next(ds.iter_images())

    detections = detector.predict(rgb)
    estimates = estimator.estimate_batch(detections)

    logger.info("Detected %d objects:", len(estimates))
    for est in estimates:
        logger.info("  %s", est.format_label(config.classes.display_names))

    # Annotated forward-view image
    try:
        import cv2
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        annotated = annotate_frame(bgr.copy(), estimates, config.classes.display_names)
        ann_path = out_dir / "demo_annotated.jpg"
        cv2.imwrite(str(ann_path), annotated)
        logger.info("Saved annotated image: %s", ann_path)

        # Bird's-Eye View
        bev = bev_transform.warp_image(rgb)
        bev_bgr = cv2.cvtColor(bev, cv2.COLOR_RGB2BGR)
        bev_path = out_dir / "demo_bev.jpg"
        cv2.imwrite(str(bev_path), bev_bgr)
        logger.info("Saved BEV image: %s", bev_path)
    except ImportError:
        logger.warning("OpenCV not installed – skipping image writes. "
                       "Install with: pip install opencv-python")


if __name__ == "__main__":
    main()
