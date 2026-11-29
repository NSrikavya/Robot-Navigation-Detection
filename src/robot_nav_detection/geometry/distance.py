"""Geometry-based distance estimation from monocular bounding boxes."""

from __future__ import annotations

import math

from robot_nav_detection.config import AppConfig, ClassesConfig, DistanceConfig
from robot_nav_detection.geometry.camera import CameraModel
from robot_nav_detection.types import Detection, DistanceEstimate


class DistanceEstimator:
    """Estimate Euclidean distance from the camera to detected navigation objects."""

    def __init__(
        self,
        camera: CameraModel,
        classes: ClassesConfig,
        distance_cfg: DistanceConfig,
    ) -> None:
        self.camera = camera
        self.classes = classes
        self.distance_cfg = distance_cfg

    @classmethod
    def from_config(cls, config: AppConfig) -> DistanceEstimator:
        return cls(
            camera=CameraModel(config.camera),
            classes=config.classes,
            distance_cfg=config.distance,
        )

    def _pinhole_distance(self, detection: Detection) -> float | None:
        """Compute distance via pinhole similar-triangles using known object height/width."""
        bbox = detection.bbox
        cls_name = detection.class_name

        z_m: float | None = None
        if cls_name in self.classes.known_heights_m and bbox.height > 1.0:
            real_h = self.classes.known_heights_m[cls_name]
            z_m = (self.camera.fy * real_h) / bbox.height
        elif cls_name in self.classes.known_widths_m and bbox.width > 1.0:
            real_w = self.classes.known_widths_m[cls_name]
            z_m = (self.camera.fx * real_w) / bbox.width

        if z_m is None:
            return None

        cx_box, _ = bbox.center
        x_m = ((cx_box - self.camera.cx) * z_m) / self.camera.fx
        return math.hypot(x_m, z_m)

    def _ground_plane_distance(
        self, detection: Detection
    ) -> tuple[float, float, float] | None:
        """Compute (euclidean_m, bev_x_m, bev_z_m) via bottom-center ground intersection."""
        u_b, v_b = detection.bbox.bottom_center
        hit = self.camera.ground_plane_intersection(u_b, v_b)
        if hit is None:
            return None
        x_m, z_m = hit
        return (math.hypot(x_m, z_m), x_m, z_m)

    def _clamp(self, distance_m: float) -> float:
        return max(
            self.distance_cfg.min_distance_m,
            min(self.distance_cfg.max_distance_m, distance_m),
        )

    def estimate(self, detection: Detection) -> DistanceEstimate:
        """Estimate distance and optional BEV coordinates for a single detection."""
        method = self.distance_cfg.method
        pinhole_d = self._pinhole_distance(detection)
        ground_hit = self._ground_plane_distance(detection)

        bev_x = ground_hit[1] if ground_hit is not None else None
        bev_z = ground_hit[2] if ground_hit is not None else None

        if method == "pinhole":
            dist = pinhole_d if pinhole_d is not None else self.distance_cfg.max_distance_m
            used = "pinhole"
        elif method == "ground_plane":
            if ground_hit is not None:
                dist = ground_hit[0]
                used = "ground_plane"
            elif pinhole_d is not None:
                dist = pinhole_d
                used = "pinhole_fallback"
            else:
                dist = self.distance_cfg.max_distance_m
                used = "fallback"
        else:
            # Hybrid: stop signs are elevated above ground, so prefer pinhole for them.
            is_elevated = detection.class_name == "stop_sign"
            if is_elevated and pinhole_d is not None:
                dist = pinhole_d
                used = "pinhole"
            elif pinhole_d is not None and ground_hit is not None:
                dist = 0.6 * pinhole_d + 0.4 * ground_hit[0]
                used = "hybrid"
            elif pinhole_d is not None:
                dist = pinhole_d
                used = "pinhole"
            elif ground_hit is not None:
                dist = ground_hit[0]
                used = "ground_plane"
            else:
                dist = self.distance_cfg.max_distance_m
                used = "fallback"

        return DistanceEstimate(
            detection=detection,
            distance_m=self._clamp(dist),
            method=used,
            bev_x_m=bev_x,
            bev_z_m=bev_z,
        )

    def estimate_batch(self, detections: list[Detection]) -> list[DistanceEstimate]:
        """Estimate distances for all detections in a frame."""
        return [self.estimate(det) for det in detections]
