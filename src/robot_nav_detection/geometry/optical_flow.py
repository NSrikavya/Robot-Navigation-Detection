"""Lucas-Kanade optical flow tracking for moving cones across frames (Extra Credit)."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, sobel

from robot_nav_detection.types import BoundingBox, Detection, TrackedObject


class OpticalFlowConeTracker:
    """Track moving cones across consecutive video frames using Lucas-Kanade flow."""

    def __init__(
        self,
        target_classes: tuple[str, ...] = ("cone",),
        window_radius: int = 7,
        iou_match_threshold: float = 0.25,
    ) -> None:
        self.target_classes = set(target_classes)
        self.window_radius = window_radius
        self.iou_match_threshold = iou_match_threshold
        self._prev_gray: np.ndarray | None = None
        self._active_tracks: list[TrackedObject] = []
        self._next_track_id = 1

    @staticmethod
    def _to_gray(image: np.ndarray) -> np.ndarray:
        if image.ndim == 2:
            return image.astype(np.float64)
        return (
            0.299 * image[:, :, 0]
            + 0.587 * image[:, :, 1]
            + 0.114 * image[:, :, 2]
        ).astype(np.float64)

    def _estimate_patch_flow(
        self,
        prev_gray: np.ndarray,
        curr_gray: np.ndarray,
        cx: float,
        cy: float,
    ) -> tuple[float, float]:
        """Compute Lucas-Kanade optical flow (vx, vy) around (cx, cy)."""
        h, w = prev_gray.shape
        r = self.window_radius
        ix = int(round(cx))
        iy = int(round(cy))
        x0, x1 = max(0, ix - r), min(w, ix + r + 1)
        y0, y1 = max(0, iy - r), min(h, iy + r + 1)

        if x1 - x0 < 3 or y1 - y0 < 3:
            return (0.0, 0.0)

        p_patch = gaussian_filter(prev_gray[y0:y1, x0:x1], sigma=1.0)
        c_patch = gaussian_filter(curr_gray[y0:y1, x0:x1], sigma=1.0)

        ix_grad = sobel(p_patch, axis=1) / 8.0
        iy_grad = sobel(p_patch, axis=0) / 8.0
        it_grad = c_patch - p_patch

        a11 = float(np.sum(ix_grad * ix_grad))
        a22 = float(np.sum(iy_grad * iy_grad))
        a12 = float(np.sum(ix_grad * iy_grad))
        b1 = -float(np.sum(ix_grad * it_grad))
        b2 = -float(np.sum(iy_grad * it_grad))

        det = a11 * a22 - a12 * a12
        if det < 1e-4:
            return (0.0, 0.0)

        vx = (a22 * b1 - a12 * b2) / det
        vy = (-a12 * b1 + a11 * b2) / det
        # Clamp unrealistic outliers
        vx = float(np.clip(vx, -50.0, 50.0))
        vy = float(np.clip(vy, -50.0, 50.0))
        return (vx, vy)

    def update(
        self,
        frame_rgb: np.ndarray,
        detections: list[Detection],
        distances: dict[int, float] | None = None,
    ) -> list[TrackedObject]:
        """Update tracks with a new frame and current detections."""
        curr_gray = self._to_gray(frame_rgb)
        target_dets = [
            (idx, d)
            for idx, d in enumerate(detections)
            if d.class_name in self.target_classes
        ]

        if self._prev_gray is None:
            self._prev_gray = curr_gray
            self._active_tracks = []
            for idx, det in target_dets:
                dist = distances.get(idx) if distances else None
                self._active_tracks.append(
                    TrackedObject(
                        track_id=self._next_track_id,
                        class_name=det.class_name,
                        bbox=det.bbox,
                        velocity_px_per_frame=(0.0, 0.0),
                        distance_m=dist,
                    )
                )
                self._next_track_id += 1
            return list(self._active_tracks)

        # Predict new box positions for existing tracks using optical flow
        predicted_tracks: list[tuple[TrackedObject, BoundingBox, tuple[float, float]]] = []
        for trk in self._active_tracks:
            cx, cy = trk.bbox.center
            vx, vy = self._estimate_patch_flow(self._prev_gray, curr_gray, cx, cy)
            shifted = BoundingBox(
                x1=trk.bbox.x1 + vx,
                y1=trk.bbox.y1 + vy,
                x2=trk.bbox.x2 + vx,
                y2=trk.bbox.y2 + vy,
            )
            predicted_tracks.append((trk, shifted, (vx, vy)))

        new_tracks: list[TrackedObject] = []
        matched_prev: set[int] = set()

        for idx, det in target_dets:
            best_iou = 0.0
            best_match_idx = -1
            for t_i, (_, pred_box, _) in enumerate(predicted_tracks):
                if t_i in matched_prev:
                    continue
                iou = _iou(pred_box, det.bbox)
                if iou > best_iou:
                    best_iou = iou
                    best_match_idx = t_i

            dist = distances.get(idx) if distances else None
            if best_match_idx >= 0 and best_iou >= self.iou_match_threshold:
                matched_prev.add(best_match_idx)
                old_trk, _, flow_vel = predicted_tracks[best_match_idx]
                new_tracks.append(
                    TrackedObject(
                        track_id=old_trk.track_id,
                        class_name=det.class_name,
                        bbox=det.bbox,
                        velocity_px_per_frame=flow_vel,
                        distance_m=dist,
                    )
                )
            else:
                new_tracks.append(
                    TrackedObject(
                        track_id=self._next_track_id,
                        class_name=det.class_name,
                        bbox=det.bbox,
                        velocity_px_per_frame=(0.0, 0.0),
                        distance_m=dist,
                    )
                )
                self._next_track_id += 1

        self._prev_gray = curr_gray
        self._active_tracks = new_tracks
        return list(new_tracks)


def _iou(a: BoundingBox, b: BoundingBox) -> float:
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = a.area + b.area - inter
    return inter / union if union > 0.0 else 0.0
