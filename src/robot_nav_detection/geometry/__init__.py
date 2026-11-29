"""Geometry sub-package: camera model, distance estimation, and extra-credit modules."""

from robot_nav_detection.geometry.camera import CameraModel
from robot_nav_detection.geometry.distance import DistanceEstimator
from robot_nav_detection.geometry.epipolar import StereoGeometry
from robot_nav_detection.geometry.homography import BirdEyeViewTransform
from robot_nav_detection.geometry.optical_flow import OpticalFlowConeTracker

__all__ = [
    "BirdEyeViewTransform",
    "CameraModel",
    "DistanceEstimator",
    "OpticalFlowConeTracker",
    "StereoGeometry",
]
