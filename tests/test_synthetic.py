"""Unit tests for the synthetic dataset generator."""

from __future__ import annotations

import pytest
import torch

from robot_nav_detection.data.synthetic import SyntheticNavDataset


class TestSyntheticNavDataset:
    def test_length(self) -> None:
        ds = SyntheticNavDataset(num_samples=16)
        assert len(ds) == 16

    def test_item_types(self) -> None:
        ds = SyntheticNavDataset(num_samples=4, image_size=64, grid_size=5)
        image, target = ds[0]
        assert isinstance(image, torch.Tensor)
        assert isinstance(target, torch.Tensor)

    def test_image_shape(self) -> None:
        ds = SyntheticNavDataset(num_samples=4, image_size=64, grid_size=5)
        image, _ = ds[0]
        # (C=3, H=64, W=64)
        assert image.shape == (3, 64, 64)

    def test_target_shape(self) -> None:
        ds = SyntheticNavDataset(
            num_samples=4, image_size=64, grid_size=5, num_classes=3
        )
        _, target = ds[0]
        # (5+3, 5, 5)
        assert target.shape == (8, 5, 5)

    def test_image_range(self) -> None:
        ds = SyntheticNavDataset(num_samples=8, image_size=64)
        for i in range(len(ds)):
            img, _ = ds[i]
            assert float(img.min()) >= 0.0
            assert float(img.max()) <= 1.0

    def test_target_objectness_binary(self) -> None:
        ds = SyntheticNavDataset(num_samples=16, image_size=64, grid_size=5)
        for i in range(len(ds)):
            _, target = ds[i]
            obj = target[0]
            assert ((obj == 0.0) | (obj == 1.0)).all()

    def test_reproducible_with_seed(self) -> None:
        ds1 = SyntheticNavDataset(num_samples=4, seed=99)
        ds2 = SyntheticNavDataset(num_samples=4, seed=99)
        img1, _ = ds1[0]
        img2, _ = ds2[0]
        assert torch.allclose(img1, img2)

    def test_iter_images(self) -> None:
        ds = SyntheticNavDataset(num_samples=5, image_size=32)
        images = list(ds.iter_images())
        assert len(images) == 5
        for img in images:
            assert img.shape == (32, 32, 3)
