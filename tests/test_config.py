"""Unit tests for configuration loading and validation."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
import yaml

from robot_nav_detection.config import (
    AppConfig,
    CameraConfig,
    ClassesConfig,
    DetectorConfig,
    DistanceConfig,
    OptimizationConfig,
    load_config,
)


class TestCameraConfig:
    def test_valid(self) -> None:
        cam = CameraConfig(fx=721.0, fy=721.0, cx=640.0, cy=360.0)
        assert cam.fx == pytest.approx(721.0)
        assert cam.mounting_height_m == pytest.approx(1.25)

    def test_invalid_focal(self) -> None:
        with pytest.raises(Exception):
            CameraConfig(fx=-1.0, fy=721.0, cx=640.0, cy=360.0)


class TestDetectorConfig:
    def test_valid_backend(self) -> None:
        cfg = DetectorConfig(backend="tiny")
        assert cfg.backend == "tiny"

    def test_invalid_backend(self) -> None:
        with pytest.raises(Exception):
            DetectorConfig(backend="unknown")  # type: ignore[arg-type]

    def test_confidence_range(self) -> None:
        with pytest.raises(Exception):
            DetectorConfig(confidence_threshold=1.5)


class TestLoadConfig:
    def test_load_default(self) -> None:
        cfg = load_config()
        assert isinstance(cfg, AppConfig)
        assert cfg.camera.fx > 0

    def test_load_yaml(self) -> None:
        raw = {
            "camera": {
                "fx": 500.0,
                "fy": 500.0,
                "cx": 320.0,
                "cy": 240.0,
            },
            "detector": {"backend": "tiny"},
        }
        with tempfile.NamedTemporaryFile(
            suffix=".yaml", mode="w", delete=False, encoding="utf-8"
        ) as f:
            yaml.dump(raw, f)
            tmp_path = f.name
        cfg = load_config(tmp_path)
        assert cfg.camera.fx == pytest.approx(500.0)
        assert cfg.detector.backend == "tiny"
        Path(tmp_path).unlink()
