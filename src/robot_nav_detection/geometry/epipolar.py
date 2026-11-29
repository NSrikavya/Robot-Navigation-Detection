"""Epipolar geometry and stereo disparity-depth estimation (Extra Credit)."""

from __future__ import annotations

import numpy as np


class StereoGeometry:
    """Stereo epipolar geometry and disparity-to-depth relations.

    Disparity-depth derivation for a rectified horizontal stereo pair:
        u_L - c_x = f_x * (X / Z)
        u_R - c_x = f_x * ((X - B) / Z)
        d = u_L - u_R = (f_x * B) / Z   =>   Z = (f_x * B) / d
    """

    def __init__(self, fx: float, fy: float, cx: float, cy: float, baseline_m: float) -> None:
        if fx <= 0.0 or fy <= 0.0 or baseline_m <= 0.0:
            raise ValueError("Focal lengths and stereo baseline must be positive.")
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy
        self.baseline_m = baseline_m

    def disparity_to_depth(self, disparity_px: float) -> float:
        """Compute depth Z (meters) from horizontal disparity d = u_L - u_R (pixels)."""
        if disparity_px <= 1e-6:
            raise ValueError("Disparity must be strictly positive for valid depth.")
        return (self.fx * self.baseline_m) / disparity_px

    def depth_to_disparity(self, depth_m: float) -> float:
        """Compute expected horizontal disparity (pixels) for a given depth Z (meters)."""
        if depth_m <= 1e-6:
            raise ValueError("Depth must be strictly positive.")
        return (self.fx * self.baseline_m) / depth_m

    def triangulate_point(
        self,
        left_uv: tuple[float, float],
        right_uv: tuple[float, float],
    ) -> tuple[float, float, float]:
        """Triangulate 3D point (X, Y, Z) in left-camera frame from stereo correspondences."""
        u_l, v_l = left_uv
        u_r, _ = right_uv
        disparity = u_l - u_r
        z_m = self.disparity_to_depth(disparity)
        x_m = ((u_l - self.cx) * z_m) / self.fx
        y_m = ((v_l - self.cy) * z_m) / self.fy
        return (x_m, y_m, z_m)

    def essential_matrix_pure_translation(self) -> np.ndarray:
        """Return Essential matrix E = [t]_x R for pure horizontal baseline t = [-B, 0, 0]."""
        # Skew-symmetric matrix of t = [-B, 0, 0]^T with R = I
        return np.array(
            [
                [0.0, 0.0, 0.0],
                [0.0, 0.0, self.baseline_m],
                [0.0, -self.baseline_m, 0.0],
            ],
            dtype=np.float64,
        )

    def fundamental_matrix(self) -> np.ndarray:
        """Return Fundamental matrix F = K^{-T} E K^{-1} for identical stereo intrinsics."""
        k_inv = np.array(
            [
                [1.0 / self.fx, 0.0, -self.cx / self.fx],
                [0.0, 1.0 / self.fy, -self.cy / self.fy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        return k_inv.T @ self.essential_matrix_pure_translation() @ k_inv
