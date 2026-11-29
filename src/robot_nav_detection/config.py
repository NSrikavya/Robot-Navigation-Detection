"""Typed application configuration loaded from YAML."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator


class CameraConfig(BaseModel):
    """Pinhole camera intrinsics and robot mounting extrinsics."""

    fx: float = Field(gt=0.0, description="Horizontal focal length in pixels")
    fy: float = Field(gt=0.0, description="Vertical focal length in pixels")
    cx: float = Field(ge=0.0, description="Principal point x-coordinate in pixels")
    cy: float = Field(ge=0.0, description="Principal point y-coordinate in pixels")
    image_width: int = Field(gt=0, default=1280)
    image_height: int = Field(gt=0, default=720)
    mounting_height_m: float = Field(gt=0.0, default=1.25)
    pitch_deg: float = Field(default=0.0, description="Downward pitch angle in degrees")
    stereo_baseline_m: float = Field(gt=0.0, default=0.12)


class ClassesConfig(BaseModel):
    """Target navigation classes and physical priors."""

    names: list[str] = Field(default_factory=lambda: ["cone", "barrier", "stop_sign"])
    display_names: dict[str, str] = Field(
        default_factory=lambda: {
            "cone": "Cone",
            "barrier": "Barrier",
            "stop_sign": "Stop Sign",
        }
    )
    known_heights_m: dict[str, float] = Field(
        default_factory=lambda: {
            "cone": 0.70,
            "barrier": 1.00,
            "stop_sign": 0.75,
        }
    )
    known_widths_m: dict[str, float] = Field(
        default_factory=lambda: {
            "cone": 0.38,
            "barrier": 1.50,
            "stop_sign": 0.75,
        }
    )


class DetectorConfig(BaseModel):
    """Object detector backend and inference settings."""

    backend: Literal["torchvision", "ultralytics", "tiny"] = "torchvision"
    model_name: str = "ssdlite320_mobilenet_v3_large"
    confidence_threshold: float = Field(ge=0.0, le=1.0, default=0.35)
    iou_threshold: float = Field(ge=0.0, le=1.0, default=0.45)
    input_size: tuple[int, int] = (320, 320)
    device: str = "auto"
    weights_path: str | None = None

    @field_validator("input_size")
    @classmethod
    def validate_input_size(cls, value: tuple[int, int]) -> tuple[int, int]:
        if value[0] <= 0 or value[1] <= 0:
            raise ValueError("input_size dimensions must be positive")
        return value


class DistanceConfig(BaseModel):
    """Distance estimation strategy and bounds."""

    method: Literal["pinhole", "ground_plane", "hybrid"] = "hybrid"
    min_distance_m: float = Field(gt=0.0, default=0.3)
    max_distance_m: float = Field(gt=0.0, default=80.0)


class OptimizationConfig(BaseModel):
    """Edge optimization and benchmarking settings."""

    pruning_amount: float = Field(ge=0.0, lt=1.0, default=0.30)
    quantization_dtype: Literal["qint8", "float16"] = "qint8"
    benchmark_warmup: int = Field(ge=0, default=10)
    benchmark_runs: int = Field(gt=0, default=50)


class AppConfig(BaseModel):
    """Top-level configuration container."""

    camera: CameraConfig
    classes: ClassesConfig = Field(default_factory=ClassesConfig)
    detector: DetectorConfig = Field(default_factory=DetectorConfig)
    distance: DistanceConfig = Field(default_factory=DistanceConfig)
    optimization: OptimizationConfig = Field(default_factory=OptimizationConfig)


def load_config(path: str | Path | None = None) -> AppConfig:
    """Load configuration from a YAML file, or return defaults if path is None."""
    if path is None:
        default_path = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"
        if default_path.exists():
            path = default_path
        else:
            return AppConfig(
                camera=CameraConfig(fx=721.5377, fy=721.5377, cx=640.0, cy=360.0)
            )

    with Path(path).open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    return AppConfig.model_validate(raw)
