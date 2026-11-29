"""Abstract base interface for object detector backends."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import torch

from robot_nav_detection.types import Detection


def resolve_device(device: str = "auto") -> torch.device:
    """Resolve 'auto' to CUDA if available, otherwise CPU."""
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


class ObjectDetector(ABC):
    """Unified interface for all object detection backends."""

    @property
    @abstractmethod
    def class_names(self) -> list[str]:
        """Ordered list of class names indexed by class_id."""

    @property
    @abstractmethod
    def device(self) -> torch.device:
        """Execution device for inference."""

    @abstractmethod
    def predict(self, image: np.ndarray) -> list[Detection]:
        """Run object detection on an RGB uint8 HxWx3 numpy image."""

    def get_torch_module(self) -> torch.nn.Module | None:
        """Return underlying PyTorch module for optimization/benchmarking if available."""
        return None
