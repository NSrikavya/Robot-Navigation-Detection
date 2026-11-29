"""Torchvision and Ultralytics YOLO detector backends with transfer learning.

Design principles
-----------------
* All backends implement ``ObjectDetector`` – callers are backend-agnostic.
* Pretrained ImageNet weights are used by default; the detection head is
  replaced for the three navigation classes (cone, barrier, stop_sign).
* The ``UltralyticsDetector`` exposes ``fine_tune()`` for supervised training
  on the BDD100K-derived YOLO dataset produced by ``data.bdd100k``.
* ``create_detector()`` is the single factory used by both the CLI and tests.
"""

from __future__ import annotations

import numpy as np
import torch

from robot_nav_detection.config import AppConfig
from robot_nav_detection.detection.base import ObjectDetector, resolve_device
from robot_nav_detection.detection.tiny_detector import TinyNavDetector
from robot_nav_detection.types import BoundingBox, Detection


# ---------------------------------------------------------------------------
# Torchvision backend
# ---------------------------------------------------------------------------

class TorchvisionDetector(ObjectDetector):
    """Transfer-learning detector backed by torchvision detection models.

    Supported architectures
    -----------------------
    * ``ssdlite320_mobilenet_v3_large`` – fastest; ideal for edge robotics.
    * ``fasterrcnn_mobilenet_v3_large_320_fpn`` – higher accuracy, still mobile.
    * ``fasterrcnn_resnet50_fpn_v2`` – most accurate, needs a capable GPU.

    The classification head is replaced with a fresh head sized for
    ``num_classes + 1`` (background = class 0).  All other weights are
    initialised from COCO pretrained checkpoints unless ``pretrained=False``.
    """

    SUPPORTED_MODELS: tuple[str, ...] = (
        "ssdlite320_mobilenet_v3_large",
        "fasterrcnn_mobilenet_v3_large_320_fpn",
        "fasterrcnn_resnet50_fpn_v2",
    )

    def __init__(
        self,
        model_name: str = "ssdlite320_mobilenet_v3_large",
        class_names: list[str] | None = None,
        confidence_threshold: float = 0.35,
        device: str = "auto",
        pretrained: bool = True,
        weights_path: str | None = None,
    ) -> None:
        try:
            import torchvision.models.detection as tv_det
            from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
        except ImportError as exc:
            raise ImportError(
                "torchvision is required for TorchvisionDetector. "
                "Install with `pip install torchvision` or use backend='tiny'."
            ) from exc

        self._class_names: list[str] = class_names or ["cone", "barrier", "stop_sign"]
        self.confidence_threshold = confidence_threshold
        self._device = resolve_device(device)
        # +1 for the implicit background class (index 0 in torchvision heads)
        num_classes = len(self._class_names) + 1

        if model_name == "ssdlite320_mobilenet_v3_large":
            from functools import partial

            weights = "DEFAULT" if pretrained else None
            self.model = tv_det.ssdlite320_mobilenet_v3_large(weights=weights)
            in_channels = [
                m[0].in_channels if hasattr(m[0], "in_channels") else m[0][0].in_channels
                for m in self.model.head.classification_head.module_list
            ]
            num_anchors = self.model.anchor_generator.num_anchors_per_location()
            self.model.head.classification_head = (
                tv_det.ssdlite.SSDLiteClassificationHead(
                    in_channels,
                    num_anchors,
                    num_classes,
                    norm_layer=partial(torch.nn.BatchNorm2d, eps=0.001, momentum=0.03),
                )
            )
        elif model_name in (
            "fasterrcnn_mobilenet_v3_large_320_fpn",
            "fasterrcnn_resnet50_fpn_v2",
        ):
            weights = "DEFAULT" if pretrained else None
            builder = getattr(tv_det, model_name)
            self.model = builder(weights=weights)
            in_features = self.model.roi_heads.box_predictor.cls_score.in_features
            self.model.roi_heads.box_predictor = FastRCNNPredictor(
                in_features, num_classes
            )
        else:
            raise ValueError(
                f"Unsupported torchvision model '{model_name}'. "
                f"Choose from {self.SUPPORTED_MODELS}."
            )

        if weights_path is not None:
            state = torch.load(weights_path, map_location=self._device, weights_only=True)
            self.model.load_state_dict(state)

        self.model.to(self._device)
        self.model.eval()

    # ------------------------------------------------------------------
    # ObjectDetector interface
    # ------------------------------------------------------------------

    @property
    def class_names(self) -> list[str]:
        return self._class_names

    @property
    def device(self) -> torch.device:
        return self._device

    def get_torch_module(self) -> torch.nn.Module:
        return self.model

    @torch.inference_mode()
    def predict(self, image: np.ndarray) -> list[Detection]:
        """Run SSD/Faster-RCNN inference on an RGB uint8 HxWx3 numpy image."""
        tensor = (
            torch.from_numpy(image).permute(2, 0, 1).float().div(255.0).to(self._device)
        )
        outputs = self.model([tensor])[0]

        detections: list[Detection] = []
        boxes = outputs["boxes"].cpu().tolist()
        labels = outputs["labels"].cpu().tolist()
        scores = outputs["scores"].cpu().tolist()

        for box, label, score in zip(boxes, labels, scores, strict=True):
            if score < self.confidence_threshold or label <= 0:
                continue
            cls_idx = label - 1  # shift back from 1-indexed to 0-indexed
            if cls_idx >= len(self._class_names):
                continue
            detections.append(
                Detection(
                    class_id=cls_idx,
                    class_name=self._class_names[cls_idx],
                    confidence=float(score),
                    bbox=BoundingBox(x1=box[0], y1=box[1], x2=box[2], y2=box[3]),
                )
            )
        return detections


# ---------------------------------------------------------------------------
# Ultralytics YOLO backend (fine-tuning + inference)
# ---------------------------------------------------------------------------

class UltralyticsDetector(ObjectDetector):
    """Ultralytics YOLOv8 / YOLO11 detector backend.

    Use this backend for fine-tuning on converted BDD100K labels.  The
    ``fine_tune()`` method delegates directly to Ultralytics' trainer which
    handles data augmentation, mixed-precision, and checkpoint saving.

    Inference maps the model's own class ordering to the navigation class list
    when custom weights are loaded; it falls back to string class IDs from the
    YOLO output for any unexpected classes.
    """

    def __init__(
        self,
        model_name: str = "yolov8n.pt",
        class_names: list[str] | None = None,
        confidence_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        device: str = "auto",
        weights_path: str | None = None,
    ) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "ultralytics is required for UltralyticsDetector. "
                "Install with `pip install ultralytics` or use backend='tiny'."
            ) from exc

        self._class_names: list[str] = class_names or ["cone", "barrier", "stop_sign"]
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self._device = resolve_device(device)
        # Custom weights override model_name when provided
        self.model = YOLO(weights_path or model_name)

    @property
    def class_names(self) -> list[str]:
        return self._class_names

    @property
    def device(self) -> torch.device:
        return self._device

    def get_torch_module(self) -> torch.nn.Module | None:
        return getattr(self.model, "model", None)

    def predict(self, image: np.ndarray) -> list[Detection]:
        results = self.model.predict(
            source=image,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            device=str(self._device),
            verbose=False,
        )
        detections: list[Detection] = []
        if not results:
            return detections

        boxes = results[0].boxes
        if boxes is None:
            return detections

        xyxy_list = boxes.xyxy.cpu().tolist()
        cls_list = boxes.cls.int().cpu().tolist()
        conf_list = boxes.conf.cpu().tolist()

        for box, cid, conf in zip(xyxy_list, cls_list, conf_list, strict=True):
            name = (
                self._class_names[cid]
                if 0 <= cid < len(self._class_names)
                else str(cid)
            )
            detections.append(
                Detection(
                    class_id=int(cid),
                    class_name=name,
                    confidence=float(conf),
                    bbox=BoundingBox(x1=box[0], y1=box[1], x2=box[2], y2=box[3]),
                )
            )
        return detections

    def fine_tune(
        self,
        data_yaml: str,
        epochs: int = 50,
        imgsz: int = 640,
        batch: int = 16,
        project: str = "runs/detect",
        name: str = "nav_detector",
        patience: int = 20,
        amp: bool = True,
    ) -> object:
        """Fine-tune pretrained YOLO weights on converted BDD100K navigation data.

        Parameters
        ----------
        data_yaml:
            Path to the YOLO dataset config produced by ``data.bdd100k``.
        epochs:
            Maximum training epochs.
        imgsz:
            Input image size (square) used during training.
        batch:
            Batch size; set to -1 for Ultralytics auto-batch.
        project:
            Root directory for Ultralytics run artifacts.
        name:
            Experiment sub-directory name.
        patience:
            Early stopping patience (epochs without mAP improvement).
        amp:
            Enable automatic mixed precision (requires CUDA).

        Returns
        -------
        Ultralytics ``Results`` object from the training run.
        """
        return self.model.train(
            data=data_yaml,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            device=str(self._device),
            project=project,
            name=name,
            patience=patience,
            amp=amp,
            exist_ok=True,
        )

    def export_onnx(self, output_path: str, imgsz: int = 640) -> str:
        """Export the YOLO model to ONNX via Ultralytics' exporter."""
        return self.model.export(format="onnx", imgsz=imgsz, simplify=True)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def create_detector(config: AppConfig) -> ObjectDetector:
    """Instantiate and return the configured object detector backend.

    Reads ``config.detector.backend`` and delegates to the appropriate class.
    Valid backend names: ``torchvision``, ``ultralytics``, ``tiny``.
    """
    det_cfg = config.detector
    cls_names = config.classes.names

    if det_cfg.backend == "tiny":
        return TinyNavDetector(
            class_names=cls_names,
            input_size=det_cfg.input_size,
            confidence_threshold=det_cfg.confidence_threshold,
            iou_threshold=det_cfg.iou_threshold,
            device=det_cfg.device,
            weights_path=det_cfg.weights_path,
        )
    if det_cfg.backend == "torchvision":
        return TorchvisionDetector(
            model_name=det_cfg.model_name,
            class_names=cls_names,
            confidence_threshold=det_cfg.confidence_threshold,
            device=det_cfg.device,
            weights_path=det_cfg.weights_path,
        )
    if det_cfg.backend == "ultralytics":
        return UltralyticsDetector(
            model_name=det_cfg.model_name,
            class_names=cls_names,
            confidence_threshold=det_cfg.confidence_threshold,
            iou_threshold=det_cfg.iou_threshold,
            device=det_cfg.device,
            weights_path=det_cfg.weights_path,
        )
    raise ValueError(
        f"Unknown detector backend '{det_cfg.backend}'. "
        "Expected one of: torchvision, ultralytics, tiny."
    )
