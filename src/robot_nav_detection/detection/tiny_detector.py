"""Lightweight pure-PyTorch depthwise-separable detector for edge robotics.

Provides a self-contained, zero-extra-dependency PyTorch architecture suitable for
transfer learning, structured/unstructured pruning, INT8 quantization, and CPU/GPU
FPS benchmarking without requiring external model weights or internet access.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from robot_nav_detection.detection.base import ObjectDetector, resolve_device
from robot_nav_detection.types import BoundingBox, Detection


class DepthwiseSeparableBlock(nn.Module):
    """MobileNet-style depthwise separable convolution block."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            groups=in_channels,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.bn1(self.depthwise(x)))
        x = self.act(self.bn2(self.pointwise(x)))
        return x


class TinyNavNet(nn.Module):
    """Single-stage grid-based detector with a MobileNet-style lightweight backbone."""

    def __init__(self, num_classes: int = 3, grid_size: int = 10) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.grid_size = grid_size

        self.backbone = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            DepthwiseSeparableBlock(16, 32, stride=2),
            DepthwiseSeparableBlock(32, 64, stride=2),
            DepthwiseSeparableBlock(64, 128, stride=2),
            DepthwiseSeparableBlock(128, 128, stride=2),
            nn.AdaptiveAvgPool2d((grid_size, grid_size)),
        )
        # Per-grid-cell prediction: [objectness, cx, cy, w, h, class_logits...]
        out_channels = 5 + num_classes
        self.head = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, out_channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.head(features)


class TinyNavDetector(ObjectDetector):
    """Wrapper around TinyNavNet implementing the ObjectDetector interface."""

    def __init__(
        self,
        class_names: list[str] | None = None,
        input_size: tuple[int, int] = (320, 320),
        confidence_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        device: str = "auto",
        weights_path: str | None = None,
    ) -> None:
        self._class_names = class_names or ["cone", "barrier", "stop_sign"]
        self.input_size = input_size
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self._device = resolve_device(device)

        self.model = TinyNavNet(num_classes=len(self._class_names)).to(self._device)
        if weights_path is not None:
            state = torch.load(weights_path, map_location=self._device, weights_only=True)
            self.model.load_state_dict(state)
        self.model.eval()

    @property
    def class_names(self) -> list[str]:
        return self._class_names

    @property
    def device(self) -> torch.device:
        return self._device

    def get_torch_module(self) -> nn.Module:
        return self.model

    def _preprocess(self, image: np.ndarray) -> torch.Tensor:
        tensor = torch.from_numpy(image).permute(2, 0, 1).float().unsqueeze(0) / 255.0
        tensor = torch.nn.functional.interpolate(
            tensor,
            size=self.input_size,
            mode="bilinear",
            align_corners=False,
        )
        return tensor.to(self._device)

    @staticmethod
    def _nms(detections: list[Detection], iou_threshold: float) -> list[Detection]:
        if not detections:
            return []
        ordered = sorted(detections, key=lambda d: d.confidence, reverse=True)
        kept: list[Detection] = []
        while ordered:
            best = ordered.pop(0)
            kept.append(best)
            ordered = [
                cand
                for cand in ordered
                if cand.class_id != best.class_id
                or _box_iou(best.bbox, cand.bbox) < iou_threshold
            ]
        return kept

    @torch.inference_mode()
    def predict(self, image: np.ndarray) -> list[Detection]:
        orig_h, orig_w = image.shape[:2]
        inp = self._preprocess(image)
        preds = self.model(inp)[0]  # (5 + C, G, G)

        _, grid_h, grid_w = preds.shape
        objectness = torch.sigmoid(preds[0])
        box_xy = torch.sigmoid(preds[1:3])
        box_wh = torch.sigmoid(preds[3:5])
        cls_probs = torch.softmax(preds[5:], dim=0)

        cls_scores, cls_ids = torch.max(cls_probs, dim=0)
        scores = objectness * cls_scores

        detections: list[Detection] = []
        ys, xs = torch.where(scores >= self.confidence_threshold)
        for gy, gx in zip(ys.tolist(), xs.tolist(), strict=True):
            conf = float(scores[gy, gx].item())
            cid = int(cls_ids[gy, gx].item())

            cx_norm = (gx + float(box_xy[0, gy, gx].item())) / grid_w
            cy_norm = (gy + float(box_xy[1, gy, gx].item())) / grid_h
            w_norm = float(box_wh[0, gy, gx].item())
            h_norm = float(box_wh[1, gy, gx].item())

            x1 = max(0.0, (cx_norm - 0.5 * w_norm) * orig_w)
            y1 = max(0.0, (cy_norm - 0.5 * h_norm) * orig_h)
            x2 = min(float(orig_w), (cx_norm + 0.5 * w_norm) * orig_w)
            y2 = min(float(orig_h), (cy_norm + 0.5 * h_norm) * orig_h)

            if x2 > x1 and y2 > y1:
                detections.append(
                    Detection(
                        class_id=cid,
                        class_name=self._class_names[cid],
                        confidence=conf,
                        bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
                    )
                )

        return self._nms(detections, self.iou_threshold)


def _box_iou(a: BoundingBox, b: BoundingBox) -> float:
    inter_x1 = max(a.x1, b.x1)
    inter_y1 = max(a.y1, b.y1)
    inter_x2 = min(a.x2, b.x2)
    inter_y2 = min(a.y2, b.y2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter = inter_w * inter_h
    union = a.area + b.area - inter
    return inter / union if union > 0.0 else 0.0
