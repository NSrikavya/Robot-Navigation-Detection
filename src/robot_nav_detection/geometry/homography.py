"""Homography / Inverse Perspective Mapping (IPM) to Bird's-Eye View (Extra Credit)."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import map_coordinates

from robot_nav_detection.geometry.camera import CameraModel


class BirdEyeViewTransform:
    """Warp forward-facing camera images and ground points to a metric Bird's-Eye View."""

    def __init__(
        self,
        homography_img_to_bev: np.ndarray,
        bev_size: tuple[int, int] = (400, 400),
        meters_per_pixel: float = 0.05,
    ) -> None:
        if homography_img_to_bev.shape != (3, 3):
            raise ValueError("Homography must be a 3x3 matrix.")
        self.homography = homography_img_to_bev.astype(np.float64)
        self.homography_inv = np.linalg.inv(self.homography)
        self.bev_size = bev_size  # (width, height)
        self.meters_per_pixel = meters_per_pixel

    @classmethod
    def from_point_correspondences(
        cls,
        src_points: np.ndarray,
        dst_points: np.ndarray,
        bev_size: tuple[int, int] = (400, 400),
        meters_per_pixel: float = 0.05,
    ) -> BirdEyeViewTransform:
        """Estimate planar homography H via Direct Linear Transform (DLT) from 4+ points."""
        if src_points.shape != dst_points.shape or src_points.shape[0] < 4:
            raise ValueError("Need at least 4 matching 2D point pairs (Nx2).")

        a_rows: list[list[float]] = []
        for (x, y), (u, v) in zip(src_points, dst_points, strict=True):
            a_rows.append([-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u])
            a_rows.append([0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v])

        _, _, vt = np.linalg.svd(np.asarray(a_rows, dtype=np.float64))
        h = vt[-1].reshape(3, 3)
        if abs(h[2, 2]) > 1e-12:
            h = h / h[2, 2]
        return cls(h, bev_size=bev_size, meters_per_pixel=meters_per_pixel)

    @classmethod
    def from_camera_model(
        cls,
        camera: CameraModel,
        bev_size: tuple[int, int] = (400, 400),
        x_range_m: tuple[float, float] = (-10.0, 10.0),
        z_range_m: tuple[float, float] = (2.0, 22.0),
    ) -> BirdEyeViewTransform:
        """Derive ground-plane homography directly from camera intrinsics and height."""
        bev_w, bev_h = bev_size
        x_min, x_max = x_range_m
        z_min, z_max = z_range_m

        # Four corners on the ground plane Y_level = mounting_height_m
        world_corners = [
            (x_min, z_max),
            (x_max, z_max),
            (x_max, z_min),
            (x_min, z_min),
        ]
        bev_corners = np.array(
            [
                [0.0, 0.0],
                [float(bev_w - 1), 0.0],
                [float(bev_w - 1), float(bev_h - 1)],
                [0.0, float(bev_h - 1)],
            ],
            dtype=np.float64,
        )

        # Project ground corners into image coordinates
        img_corners: list[list[float]] = []
        for x_w, z_w in world_corners:
            u, v = camera.project_point(x_w, camera.mounting_height_m, z_w)
            img_corners.append([u, v])

        meters_per_px = (x_max - x_min) / max(1, bev_w)
        return cls.from_point_correspondences(
            src_points=np.asarray(img_corners, dtype=np.float64),
            dst_points=bev_corners,
            bev_size=bev_size,
            meters_per_pixel=meters_per_px,
        )

    def project_pixel_to_bev(self, u: float, v: float) -> tuple[float, float]:
        """Map an image pixel (u, v) to BEV pixel coordinates (bx, by)."""
        pt = self.homography @ np.array([u, v, 1.0], dtype=np.float64)
        if abs(pt[2]) < 1e-9:
            return (0.0, 0.0)
        return (float(pt[0] / pt[2]), float(pt[1] / pt[2]))

    def warp_image(self, image: np.ndarray) -> np.ndarray:
        """Warp an RGB uint8 HxWx3 image into a Bird's-Eye View image."""
        bev_w, bev_h = self.bev_size
        grid_x, grid_y = np.meshgrid(
            np.arange(bev_w, dtype=np.float64),
            np.arange(bev_h, dtype=np.float64),
        )
        ones = np.ones_like(grid_x)
        bev_coords = np.stack([grid_x, grid_y, ones], axis=0).reshape(3, -1)
        src_coords = self.homography_inv @ bev_coords
        w = np.where(np.abs(src_coords[2]) > 1e-8, src_coords[2], 1e-8)
        src_x = (src_coords[0] / w).reshape(bev_h, bev_w)
        src_y = (src_coords[1] / w).reshape(bev_h, bev_w)

        warped = np.zeros((bev_h, bev_w, image.shape[2]), dtype=image.dtype)
        for ch in range(image.shape[2]):
            sampled = map_coordinates(
                image[:, :, ch],
                [src_y, src_x],
                order=1,
                mode="constant",
                cval=0.0,
            )
            warped[:, :, ch] = np.clip(sampled, 0, 255).astype(image.dtype)
        return warped
