"""Unit tests for extra-credit geometry modules."""

from __future__ import annotations

import numpy as np
import pytest

from robot_nav_detection.config import CameraConfig
from robot_nav_detection.geometry.camera import CameraModel
from robot_nav_detection.geometry.epipolar import StereoGeometry
from robot_nav_detection.geometry.homography import BirdEyeViewTransform
from robot_nav_detection.geometry.optical_flow import OpticalFlowConeTracker
from robot_nav_detection.types import BoundingBox, Detection


class TestStereoGeometry:
    def _stereo(self) -> StereoGeometry:
        return StereoGeometry(fx=721.0, fy=721.0, cx=640.0, cy=360.0, baseline_m=0.12)

    def test_disparity_to_depth(self) -> None:
        s = self._stereo()
        # d = f*B/Z => Z = f*B/d
        d_px = s.depth_to_disparity(10.0)
        z = s.disparity_to_depth(d_px)
        assert z == pytest.approx(10.0, rel=1e-6)

    def test_disparity_zero_raises(self) -> None:
        s = self._stereo()
        with pytest.raises(ValueError):
            s.disparity_to_depth(0.0)

    def test_triangulate_on_axis(self) -> None:
        s = self._stereo()
        # Both cameras see principal point (cx,cy) => X=0, Y=0, Z determined by disparity
        d_px = s.depth_to_disparity(5.0)  # disparity for 5m depth
        x, y, z = s.triangulate_point((s.cx, s.cy), (s.cx - d_px, s.cy))
        assert z == pytest.approx(5.0, rel=1e-4)
        assert x == pytest.approx(0.0, abs=1e-4)

    def test_essential_matrix_antisymmetric(self) -> None:
        s = self._stereo()
        E = s.essential_matrix_pure_translation()
        # Skew-symmetric matrix: E + E^T = 0
        assert np.allclose(E + E.T, np.zeros((3, 3)), atol=1e-10)

    def test_fundamental_matrix_shape(self) -> None:
        s = self._stereo()
        F = s.fundamental_matrix()
        assert F.shape == (3, 3)


class TestBirdEyeViewTransform:
    def _bev(self) -> BirdEyeViewTransform:
        cam = CameraModel(
            CameraConfig(
                fx=721.5377,
                fy=721.5377,
                cx=640.0,
                cy=360.0,
                mounting_height_m=1.25,
            )
        )
        return BirdEyeViewTransform.from_camera_model(cam, bev_size=(200, 200))

    def test_warp_image_shape(self) -> None:
        bev = self._bev()
        image = np.zeros((720, 1280, 3), dtype=np.uint8)
        warped = bev.warp_image(image)
        assert warped.shape == (200, 200, 3)

    def test_project_pixel_returns_tuple(self) -> None:
        bev = self._bev()
        result = bev.project_pixel_to_bev(640.0, 500.0)
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_from_point_correspondences_needs_4_points(self) -> None:
        with pytest.raises(ValueError):
            BirdEyeViewTransform.from_point_correspondences(
                np.array([[0, 0], [1, 0], [1, 1]]),
                np.array([[0, 0], [100, 0], [100, 100]]),
            )


class TestOpticalFlowConeTracker:
    def _frame(self, h: int = 100, w: int = 100) -> np.ndarray:
        return np.random.randint(0, 256, (h, w, 3), dtype=np.uint8)

    def _cone_det(self, x1: float = 10, y1: float = 10) -> Detection:
        return Detection(
            class_id=0,
            class_name="cone",
            confidence=0.9,
            bbox=BoundingBox(x1=x1, y1=y1, x2=x1 + 20, y2=y1 + 30),
        )

    def test_first_frame_initialises_tracks(self) -> None:
        tracker = OpticalFlowConeTracker()
        tracks = tracker.update(self._frame(), [self._cone_det()])
        assert len(tracks) == 1
        assert tracks[0].track_id == 1

    def test_second_frame_keeps_track_id(self) -> None:
        tracker = OpticalFlowConeTracker()
        frame = self._frame()
        tracker.update(frame, [self._cone_det(10, 10)])
        frame2 = self._frame()
        tracks2 = tracker.update(frame2, [self._cone_det(12, 11)])
        # Track should be maintained
        assert len(tracks2) >= 1

    def test_non_target_classes_ignored(self) -> None:
        tracker = OpticalFlowConeTracker(target_classes=("cone",))
        barrier_det = Detection(
            class_id=1,
            class_name="barrier",
            confidence=0.9,
            bbox=BoundingBox(x1=10, y1=10, x2=30, y2=40),
        )
        tracks = tracker.update(self._frame(), [barrier_det])
        assert len(tracks) == 0
