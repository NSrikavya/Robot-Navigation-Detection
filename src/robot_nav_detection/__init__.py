"""Robot Navigation Detection & Distance Estimation package."""

from robot_nav_detection.config import AppConfig, load_config
from robot_nav_detection.types import (
    BoundingBox,
    Detection,
    DistanceEstimate,
    FrameResult,
    TrackedObject,
)

__version__ = "0.1.0"

__all__ = [
    "AppConfig",
    "BoundingBox",
    "Detection",
    "DistanceEstimate",
    "FrameResult",
    "TrackedObject",
    "__version__",
    "load_config",
]
