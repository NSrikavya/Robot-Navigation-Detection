"""Pinhole camera model, intrinsics, and ray-ground intersection."""

from __future__ import annotations

import math

import numpy as np

from robot_nav_detection.config import CameraConfig


class CameraModel:
    """Pinhole camera model with mounting height and pitch extrinsics.

    Camera coordinate convention:
        X: right (meters)
        Y: down (meters)
        Z: forward along optical axis (meters)
    """

    def __init__(self, config: CameraConfig) -> None:
        self.config = config
        self.fx = config.fx
        self.fy = config.fy
        self.cx = config.cx
        self.cy = config.cy
        self.mounting_height_m = config.mounting_height_m
        self.pitch_rad = math.radians(config.pitch_deg)

        self.k_matrix = np.array(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        self.k_inv = np.linalg.inv(self.k_matrix)

    @classmethod
    def from_config(cls, config: CameraConfig) -> CameraModel:
        return cls(config)

    def project_point(self, x_m: float, y_m: float, z_m: float) -> tuple[float, float]:
        """Project a 3D point in camera frame (meters) to pixel (u, v)."""
        if z_m <= 1e-6:
            raise ValueError("Cannot project point behind or on camera plane (Z <= 0).")
        u = self.fx * (x_m / z_m) + self.cx
        v = self.fy * (y_m / z_m) + self.cy
        return (u, v)

    def backproject_ray(self, u: float, v: float) -> np.ndarray:
        """Return unit-depth ray [x/z, y/z, 1] in camera coordinates for pixel (u, v)."""
        pixel = np.array([u, v, 1.0], dtype=np.float64)
        return self.k_inv @ pixel

    def ground_plane_intersection(
        self, u: float, v: float
    ) -> tuple[float, float] | None:
        """Intersect pixel ray with the flat ground plane Y_world = mounting_height_m.

        Returns (X_robot_m, Z_robot_m) in robot ground frame where Z_robot is forward
        and X_robot is lateral right, or None if the ray points at/above the horizon.
        """
        ray_cam = self.backproject_ray(u, v)
        # Rotate camera ray into level robot frame (undo downward pitch around X-axis)
        cos_p = math.cos(self.pitch_rad)
        sin_p = math.sin(self.pitch_rad)
        rot_x = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, cos_p, sin_p],
                [0.0, -sin_p, cos_p],
            ],
            dtype=np.float64,
        )
        ray_level = rot_x @ ray_cam

        # Ground plane is at Y_level = +mounting_height_m (camera is height above ground)
        if ray_level[1] <= 1e-4:
            return None

        scale = self.mounting_height_m / ray_level[1]
        x_m = float(ray_level[0] * scale)
        z_m = float(ray_level[2] * scale)
        if z_m <= 0.0:
            return None
        return (x_m, z_m)
