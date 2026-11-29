"""Unit tests for the core domain data structures (types.py)."""

from __future__ import annotations

import pytest

from robot_nav_detection.types import BoundingBox, Detection, DistanceEstimate, FrameResult


class TestBoundingBox:
    def test_width_height(self) -> None:
        box = BoundingBox(x1=10, y1=20, x2=60, y2=80)
        assert box.width == pytest.approx(50.0)
        assert box.height == pytest.approx(60.0)

    def test_center(self) -> None:
        box = BoundingBox(x1=10, y1=20, x2=60, y2=80)
        cx, cy = box.center
        assert cx == pytest.approx(35.0)
        assert cy == pytest.approx(50.0)

    def test_bottom_center(self) -> None:
        box = BoundingBox(x1=10, y1=20, x2=60, y2=80)
        bx, by = box.bottom_center
        assert bx == pytest.approx(35.0)
        assert by == pytest.approx(80.0)

    def test_area(self) -> None:
        box = BoundingBox(x1=0, y1=0, x2=10, y2=5)
        assert box.area == pytest.approx(50.0)

    def test_zero_area_degenerate(self) -> None:
        box = BoundingBox(x1=5, y1=5, x2=5, y2=5)
        assert box.width == pytest.approx(0.0)
        assert box.height == pytest.approx(0.0)
        assert box.area == pytest.approx(0.0)

    def test_negative_coords_clamped(self) -> None:
        box = BoundingBox(x1=10, y1=10, x2=5, y2=5)
        assert box.width == pytest.approx(0.0)
        assert box.height == pytest.approx(0.0)


class TestDetection:
    def _make_detection(self) -> Detection:
        return Detection(
            class_id=0,
            class_name="cone",
            confidence=0.9,
            bbox=BoundingBox(x1=100, y1=200, x2=150, y2=300),
        )

    def test_fields(self) -> None:
        det = self._make_detection()
        assert det.class_id == 0
        assert det.class_name == "cone"
        assert det.confidence == pytest.approx(0.9)

    def test_immutable(self) -> None:
        det = self._make_detection()
        with pytest.raises((AttributeError, TypeError)):
            det.confidence = 0.5  # type: ignore[misc]


class TestDistanceEstimate:
    def _make(self, name: str = "cone", dist: float = 5.0) -> DistanceEstimate:
        det = Detection(
            class_id=0,
            class_name=name,
            confidence=0.8,
            bbox=BoundingBox(x1=100, y1=200, x2=150, y2=300),
        )
        return DistanceEstimate(detection=det, distance_m=dist, method="pinhole")

    def test_format_label_default(self) -> None:
        est = self._make("cone", 1.5)
        assert est.format_label() == "Cone, 1.5m"

    def test_format_label_display_names(self) -> None:
        est = self._make("stop_sign", 3.2)
        label = est.format_label({"stop_sign": "Stop Sign"})
        assert label == "Stop Sign, 3.2m"

    def test_format_label_barrier(self) -> None:
        est = self._make("barrier", 10.0)
        assert est.format_label({"barrier": "Barrier"}) == "Barrier, 10.0m"


class TestFrameResult:
    def test_defaults(self) -> None:
        fr = FrameResult()
        assert fr.estimates == []
        assert fr.tracks == []
        assert fr.inference_time_ms == pytest.approx(0.0)
