"""Core domain data structures for detection, geometry, and tracking."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class BoundingBox:
    """Axis-aligned 2D bounding box in pixel coordinates (xyxy)."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) * 0.5, (self.y1 + self.y2) * 0.5)

    @property
    def bottom_center(self) -> tuple[float, float]:
        """Ground-contact proxy point at the bottom-center of the bounding box."""
        return ((self.x1 + self.x2) * 0.5, self.y2)

    @property
    def area(self) -> float:
        return self.width * self.height


@dataclass(frozen=True, slots=True)
class Detection:
    """Single object detection output from a detector backend."""

    class_id: int
    class_name: str
    confidence: float
    bbox: BoundingBox


@dataclass(frozen=True, slots=True)
class DistanceEstimate:
    """Estimated 3D range and robot-frame coordinates for a detection."""

    detection: Detection
    distance_m: float
    method: str
    bev_x_m: float | None = None
    bev_z_m: float | None = None

    def format_label(self, display_names: dict[str, str] | None = None) -> str:
        """Format label as required: e.g. 'Cone, 1.5m' or 'Stop Sign, 3.2m'."""
        name = self.detection.class_name
        if display_names and name in display_names:
            label_name = display_names[name]
        else:
            label_name = name.replace("_", " ").title()
        return f"{label_name}, {self.distance_m:.1f}m"


@dataclass(frozen=True, slots=True)
class TrackedObject:
    """Object tracked across consecutive frames via optical flow."""

    track_id: int
    class_name: str
    bbox: BoundingBox
    velocity_px_per_frame: tuple[float, float]
    distance_m: float | None = None


@dataclass(slots=True)
class FrameResult:
    """Aggregated perception output for a single camera frame."""

    estimates: list[DistanceEstimate] = field(default_factory=list)
    tracks: list[TrackedObject] = field(default_factory=list)
    inference_time_ms: float = 0.0
