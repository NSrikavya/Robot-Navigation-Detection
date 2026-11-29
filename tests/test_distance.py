"""Unit tests for monocular distance estimation."""

from __future__ import annotations

import pytest

from robot_nav_detection.config import AppConfig, CameraConfig, ClassesConfig, DistanceConfig
from robot_nav_detection.geometry.distance import DistanceEstimator
from robot_nav_detection.types import BoundingBox, Detection


def _make_config(method: str = "hybrid") -> AppConfig:
    return AppConfig(
        camera=CameraConfig(
            fx=721.5377,
            fy=721.5377,
            cx=640.0,
            cy=360.0,
            mounting_height_m=1.25,
            pitch_deg=0.0,
        ),
        distance=DistanceConfig(method=method, min_distance_m=0.3, max_distance_m=80.0),
    )


def _make_cone_detection(bbox_height_px: float = 100.0) -> Detection:
    """Create a cone detection with a known bounding-box height."""
    return Detection(
        class_id=0,
        class_name="cone",
        confidence=0.9,
        bbox=BoundingBox(
            x1=620.0,
            y1=310.0,
            x2=660.0,
            y2=310.0 + bbox_height_px,
        ),
    )


class TestDistanceEstimatorPinhole:
    def test_pinhole_known_distance(self) -> None:
        """Z = fy * H / h => for cone (H=0.70m), h=100px: Z ≈ 721*0.70/100 ≈ 5.05m."""
        config = _make_config("pinhole")
        estimator = DistanceEstimator.from_config(config)
        det = _make_cone_detection(100.0)
        result = estimator.estimate(det)
        # pinhole Z ≈ 5.05; Euclidean distance is slightly larger due to X offset
        assert 4.0 < result.distance_m < 7.0
        assert result.method == "pinhole"

    def test_closer_object_larger_box(self) -> None:
        """Larger bounding box => closer distance."""
        config = _make_config("pinhole")
        estimator = DistanceEstimator.from_config(config)
        close = estimator.estimate(_make_cone_detection(200.0))
        far = estimator.estimate(_make_cone_detection(50.0))
        assert close.distance_m < far.distance_m

    def test_clamp_max_distance(self) -> None:
        """Very small bounding box should be clamped to max_distance_m."""
        config = _make_config("pinhole")
        estimator = DistanceEstimator.from_config(config)
        det = _make_cone_detection(1.0)  # 1px height => enormous Z
        result = estimator.estimate(det)
        assert result.distance_m <= config.distance.max_distance_m


class TestDistanceEstimatorHybrid:
    def test_hybrid_returns_valid(self) -> None:
        config = _make_config("hybrid")
        estimator = DistanceEstimator.from_config(config)
        det = _make_cone_detection(80.0)
        result = estimator.estimate(det)
        assert result.distance_m > 0.0
        assert result.distance_m <= config.distance.max_distance_m

    def test_stop_sign_prefers_pinhole(self) -> None:
        config = _make_config("hybrid")
        estimator = DistanceEstimator.from_config(config)
        det = Detection(
            class_id=2,
            class_name="stop_sign",
            confidence=0.85,
            bbox=BoundingBox(x1=600, y1=300, x2=660, y2=380),
        )
        result = estimator.estimate(det)
        assert result.method == "pinhole"

    def test_estimate_batch_length(self) -> None:
        config = _make_config("hybrid")
        estimator = DistanceEstimator.from_config(config)
        dets = [_make_cone_detection(h) for h in (40.0, 80.0, 120.0)]
        results = estimator.estimate_batch(dets)
        assert len(results) == 3
