"""Unit tests for the TinyNavNet detector (no pretrained weights required)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from robot_nav_detection.detection.tiny_detector import TinyNavDetector, TinyNavNet


class TestTinyNavNet:
    def test_forward_shape(self) -> None:
        model = TinyNavNet(num_classes=3, grid_size=10)
        model.eval()
        x = torch.randn(1, 3, 320, 320)
        with torch.inference_mode():
            out = model(x)
        # Expected shape: (1, 5+3, 10, 10)  [5 regression + 3 classes]
        assert out.shape == (1, 8, 10, 10)

    def test_different_input_sizes(self) -> None:
        model = TinyNavNet(num_classes=3, grid_size=10)
        model.eval()
        for sz in (160, 320, 416):
            x = torch.randn(1, 3, sz, sz)
            with torch.inference_mode():
                out = model(x)
            # Grid size is fixed by AdaptiveAvgPool2d
            assert out.shape[2] == 10
            assert out.shape[3] == 10


class TestTinyNavDetector:
    def _detector(self) -> TinyNavDetector:
        return TinyNavDetector(
            class_names=["cone", "barrier", "stop_sign"],
            input_size=(320, 320),
            confidence_threshold=0.0,  # accept all to get some detections
        )

    def test_predict_returns_list(self) -> None:
        det = self._detector()
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        results = det.predict(image)
        assert isinstance(results, list)

    def test_predict_above_threshold(self) -> None:
        det = TinyNavDetector(
            class_names=["cone", "barrier", "stop_sign"],
            confidence_threshold=0.5,
        )
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        results = det.predict(image)
        for r in results:
            assert r.confidence >= 0.5

    def test_predict_class_names_valid(self) -> None:
        det = self._detector()
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        results = det.predict(image)
        valid = {"cone", "barrier", "stop_sign"}
        for r in results:
            assert r.class_name in valid

    def test_get_torch_module(self) -> None:
        det = self._detector()
        module = det.get_torch_module()
        assert module is not None
        assert isinstance(module, TinyNavNet)

    def test_device_property(self) -> None:
        det = self._detector()
        assert det.device.type in ("cpu", "cuda")
