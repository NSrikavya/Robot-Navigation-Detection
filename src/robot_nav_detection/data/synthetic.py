"""Synthetic YOLO-style dataset for training and unit-testing without real imagery.

Each sample is a small RGB image with randomly placed coloured blobs that act as
proxy stand-ins for cones (orange), barriers (yellow) and stop signs (red).  The
target tensor matches the grid layout expected by TinyNavNet so the trainer can
run end-to-end without real data.
"""

from __future__ import annotations

import math
import random
from typing import Generator

import numpy as np
import torch
from torch.utils.data import Dataset


CLASS_COLOURS: dict[int, tuple[int, int, int]] = {
    0: (220, 90, 10),   # cone  – orange
    1: (200, 180, 20),  # barrier – yellow
    2: (200, 20, 20),   # stop_sign – red
}


class SyntheticNavDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Return (image_tensor, target_grid) pairs for TinyNavNet fine-tuning.

    Parameters
    ----------
    num_samples:
        How many synthetic frames to generate per epoch.
    image_size:
        Square spatial resolution (pixels) for the generated images.
    grid_size:
        Grid side-length matching TinyNavNet's ``grid_size`` attribute.
    num_classes:
        Number of navigation classes (default 3: cone, barrier, stop_sign).
    max_objects_per_frame:
        Maximum number of objects planted in a single image.
    seed:
        Optional random seed for reproducibility.
    """

    def __init__(
        self,
        num_samples: int = 256,
        image_size: int = 320,
        grid_size: int = 10,
        num_classes: int = 3,
        max_objects_per_frame: int = 4,
        seed: int | None = 42,
    ) -> None:
        self.num_samples = num_samples
        self.image_size = image_size
        self.grid_size = grid_size
        self.num_classes = num_classes
        self.max_objects_per_frame = max_objects_per_frame
        self._rng = random.Random(seed)

    # ------------------------------------------------------------------
    # Dataset protocol
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image_np, objects = self._generate_frame()
        image_t = torch.from_numpy(image_np).permute(2, 0, 1).float() / 255.0
        target = self._encode_targets(objects)
        return image_t, target

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _generate_frame(
        self,
    ) -> tuple[np.ndarray, list[tuple[int, float, float, float, float]]]:
        """Return (H×W×3 uint8 image, list of (class_id, cx_n, cy_n, w_n, h_n))."""
        img = np.full(
            (self.image_size, self.image_size, 3), fill_value=60, dtype=np.uint8
        )
        # Simple gradient sky
        for row in range(self.image_size // 2):
            val = int(100 + 80 * row / (self.image_size // 2))
            img[row, :] = (val // 2, val // 2, val)

        objects: list[tuple[int, float, float, float, float]] = []
        n = self._rng.randint(1, self.max_objects_per_frame)
        for _ in range(n):
            cls_id = self._rng.randint(0, self.num_classes - 1)
            obj_w = self._rng.randint(
                self.image_size // 20, self.image_size // 6
            )
            obj_h = self._rng.randint(
                self.image_size // 20, self.image_size // 5
            )
            x1 = self._rng.randint(0, self.image_size - obj_w - 1)
            y1 = self._rng.randint(0, self.image_size - obj_h - 1)
            x2 = x1 + obj_w
            y2 = y1 + obj_h

            colour = CLASS_COLOURS.get(cls_id, (128, 128, 128))
            img[y1:y2, x1:x2] = colour

            cx_n = (x1 + x2) / (2.0 * self.image_size)
            cy_n = (y1 + y2) / (2.0 * self.image_size)
            w_n = obj_w / self.image_size
            h_n = obj_h / self.image_size
            objects.append((cls_id, cx_n, cy_n, w_n, h_n))

        return img, objects

    def _encode_targets(
        self,
        objects: list[tuple[int, float, float, float, float]],
    ) -> torch.Tensor:
        """Encode objects into a (5+C, G, G) grid tensor for TinyNavNet loss.

        Channel layout per cell:
            [0]       objectness (1 if object centre falls in this cell)
            [1:3]     (cx_in_cell, cy_in_cell) relative offsets [0,1]
            [3:5]     (w_norm, h_norm) relative to full image
            [5:5+C]   one-hot class vector
        """
        g = self.grid_size
        c = self.num_classes
        target = torch.zeros(5 + c, g, g)

        for cls_id, cx_n, cy_n, w_n, h_n in objects:
            gx = int(math.floor(cx_n * g))
            gy = int(math.floor(cy_n * g))
            gx = min(gx, g - 1)
            gy = min(gy, g - 1)

            if target[0, gy, gx] > 0.5:
                # Cell already claimed by another object – skip
                continue

            target[0, gy, gx] = 1.0
            target[1, gy, gx] = cx_n * g - gx
            target[2, gy, gx] = cy_n * g - gy
            target[3, gy, gx] = w_n
            target[4, gy, gx] = h_n
            if 0 <= cls_id < c:
                target[5 + cls_id, gy, gx] = 1.0

        return target

    # ------------------------------------------------------------------
    # Convenience iterators
    # ------------------------------------------------------------------

    def iter_images(self) -> Generator[np.ndarray, None, None]:
        """Yield raw RGB uint8 numpy images for quick visual inspection."""
        for _ in range(self.num_samples):
            img, _ = self._generate_frame()
            yield img
