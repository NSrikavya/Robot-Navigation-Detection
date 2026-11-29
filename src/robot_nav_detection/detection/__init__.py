"""Detection sub-package: abstract interface, backends, trainer, tiny model."""

from robot_nav_detection.detection.backends import (
    TorchvisionDetector,
    UltralyticsDetector,
    create_detector,
)
from robot_nav_detection.detection.base import ObjectDetector, resolve_device
from robot_nav_detection.detection.tiny_detector import TinyNavDetector, TinyNavNet
from robot_nav_detection.detection.trainer import TrainMetrics, train_tiny_detector

__all__ = [
    "ObjectDetector",
    "TinyNavDetector",
    "TinyNavNet",
    "TorchvisionDetector",
    "TrainMetrics",
    "UltralyticsDetector",
    "create_detector",
    "resolve_device",
    "train_tiny_detector",
]
