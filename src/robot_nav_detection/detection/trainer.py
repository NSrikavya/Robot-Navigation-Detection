"""Transfer-learning trainer for PyTorch detection models.

This module trains TinyNavNet on a dataset of (image_tensor, target_grid) pairs.
The composite loss combines:
  - Binary cross-entropy for objectness (cell has an object or not).
  - MSE for bounding box regression (cx, cy offsets + w, h normalised to image).
  - Cross-entropy for class prediction at positive cells.

Loss weighting follows the YOLO convention where box regression is up-weighted
to prevent objectness from dominating early training.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class TrainMetrics:
    """Per-epoch training summary reported by ``train_tiny_detector``."""

    epoch: int
    mean_loss: float
    obj_loss: float
    box_loss: float
    cls_loss: float


def train_tiny_detector(
    model: nn.Module,
    dataset: Dataset[tuple[torch.Tensor, torch.Tensor]],
    epochs: int = 10,
    batch_size: int = 8,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    lambda_box: float = 5.0,
    lambda_cls: float = 1.0,
    device: torch.device | None = None,
    save_path: str | Path | None = None,
    num_workers: int = 0,
) -> list[TrainMetrics]:
    """Fine-tune TinyNavNet on a PyTorch dataset yielding (image, target_grid) pairs.

    Parameters
    ----------
    model:
        TinyNavNet (or any compatible nn.Module) to train in-place.
    dataset:
        Dataset returning ``(image_tensor [3×H×W float32], target [5+C×G×G float32])``
        pairs.  Use ``SyntheticNavDataset`` for smoke-tests or a real YOLO-converted
        dataset for production training.
    epochs:
        Number of full dataset passes.
    batch_size:
        Mini-batch size for the DataLoader.
    lr:
        Initial learning rate for AdamW; a cosine schedule decays to ``lr/100``.
    weight_decay:
        L2 regularisation coefficient for AdamW.
    lambda_box:
        Loss weight for bounding box regression at positive cells.
    lambda_cls:
        Loss weight for classification at positive cells.
    device:
        Target device.  Defaults to CPU.
    save_path:
        If provided, the final model ``state_dict`` is saved here.
    num_workers:
        DataLoader worker processes.  Set > 0 for disk-backed datasets.

    Returns
    -------
    List of :class:`TrainMetrics` with one entry per epoch.
    """
    target_device = device or torch.device("cpu")
    model.to(target_device)
    model.train()

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(target_device.type == "cuda"),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr / 100.0)

    bce = nn.BCEWithLogitsLoss()
    mse = nn.MSELoss()
    ce = nn.CrossEntropyLoss()

    history: list[TrainMetrics] = []
    for epoch in range(1, epochs + 1):
        total_obj = total_box = total_cls = 0.0
        batches = 0
        for images, targets in loader:
            images = images.to(target_device)
            targets = targets.to(target_device)

            optimizer.zero_grad(set_to_none=True)
            preds = model(images)  # (B, 5+C, G, G)

            # Align target spatial size to prediction grid (handles grid_size mismatch)
            if targets.shape[-2:] != preds.shape[-2:]:
                import torch.nn.functional as _F
                targets = _F.interpolate(
                    targets, size=preds.shape[-2:], mode="nearest"
                )

            # --- Objectness ---
            obj_loss = bce(preds[:, 0], targets[:, 0])

            # --- Box and class regression (positive cells only) ---
            pos_mask = targets[:, 0] > 0.5  # (B, G, G) bool
            if pos_mask.any():
                box_preds = torch.sigmoid(preds[:, 1:5]).permute(0, 2, 3, 1)[pos_mask]
                box_targs = targets[:, 1:5].permute(0, 2, 3, 1)[pos_mask]
                box_loss = mse(box_preds, box_targs)

                # CrossEntropy expects (N, C) logits and (N,) int64 targets
                cls_preds = preds[:, 5:].permute(0, 2, 3, 1)[pos_mask]
                cls_targs = targets[:, 5].long()[pos_mask]
                cls_loss = ce(cls_preds, cls_targs)
            else:
                box_loss = torch.tensor(0.0, device=target_device)
                cls_loss = torch.tensor(0.0, device=target_device)

            loss = obj_loss + lambda_box * box_loss + lambda_cls * cls_loss
            loss.backward()
            # Gradient clipping prevents exploding gradients early in training
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            optimizer.step()

            total_obj += float(obj_loss.item())
            total_box += float(box_loss.item())
            total_cls += float(cls_loss.item())
            batches += 1

        scheduler.step()
        n = max(1, batches)
        mean_loss = (total_obj + lambda_box * total_box + lambda_cls * total_cls) / n
        metrics = TrainMetrics(
            epoch=epoch,
            mean_loss=mean_loss,
            obj_loss=total_obj / n,
            box_loss=total_box / n,
            cls_loss=total_cls / n,
        )
        history.append(metrics)
        logger.info(
            "Epoch %d/%d  loss=%.4f  obj=%.4f  box=%.4f  cls=%.4f",
            epoch,
            epochs,
            mean_loss,
            metrics.obj_loss,
            metrics.box_loss,
            metrics.cls_loss,
        )

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), out)
        logger.info("Model saved to %s", out)

    model.eval()
    return history
