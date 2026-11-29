"""Weight pruning utilities for compressing navigation detection models.

Pruning strategies
------------------
* **L1 unstructured** – zeros individual weights below an L1 threshold.
  Creates sparse weight tensors but typically does not reduce wall-clock latency
  without sparse compute kernels (e.g. NVIDIA cuSPARSE, ARM Ethos-U55).

* **Ln structured (channel pruning)** – zeros entire output channels ranked by
  their Ln norm.  Reduces FLOPs and wall-clock time even on dense hardware by
  shrinking effective filter counts.  Depthwise convolutions are skipped since
  they have one filter per channel and cannot be channel-pruned independently.

After pruning, ``remove_reparam=True`` (default) makes the mask permanent by
merging it into the weight tensor, eliminating the extra ``weight_orig`` /
``weight_mask`` buffers added by ``torch.nn.utils.prune``.

Usage example::

    from robot_nav_detection.optimization.pruning import (
        apply_l1_unstructured_pruning,
        apply_ln_structured_pruning,
        measure_sparsity,
    )
    pruned = apply_l1_unstructured_pruning(model, amount=0.30)
    zeros, total, ratio = measure_sparsity(pruned)
    print(f"Sparsity: {ratio:.1%}")
"""

from __future__ import annotations

import copy
import logging

import torch.nn as nn
import torch.nn.utils.prune as prune

logger = logging.getLogger(__name__)


def apply_l1_unstructured_pruning(
    model: nn.Module,
    amount: float = 0.30,
    inplace: bool = False,
    remove_reparam: bool = True,
) -> nn.Module:
    """Apply global L1 unstructured pruning to all Conv2d and Linear layers.

    Parameters
    ----------
    model:
        Source model.  A deep copy is made when ``inplace=False``.
    amount:
        Fraction of weights to zero out in ``[0.0, 1.0)``.
    inplace:
        Modify the model in-place instead of creating a copy.
    remove_reparam:
        Make the mask permanent (merge into weight tensor) after pruning.

    Returns
    -------
    Pruned ``nn.Module``.
    """
    if not 0.0 <= amount < 1.0:
        raise ValueError(f"Pruning amount must be in [0.0, 1.0), got {amount}.")

    target = model if inplace else copy.deepcopy(model)
    pruned_layers = 0
    for module in target.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            prune.l1_unstructured(module, name="weight", amount=amount)
            if remove_reparam:
                prune.remove(module, "weight")
            pruned_layers += 1

    zeros, total, ratio = measure_sparsity(target)
    logger.info(
        "L1 unstructured pruning (amount=%.0f%%) on %d layers: "
        "sparsity=%.1f%% (%d/%d weights zeroed)",
        amount * 100,
        pruned_layers,
        ratio * 100,
        zeros,
        total,
    )
    return target


def apply_ln_structured_pruning(
    model: nn.Module,
    amount: float = 0.25,
    n: int = 2,
    dim: int = 0,
    inplace: bool = False,
    remove_reparam: bool = True,
) -> nn.Module:
    """Apply Ln structured channel pruning to Conv2d and Linear layers.

    Channels are ranked by their Ln (default L2) norm and the lowest-ranked
    fraction is zeroed.  Depthwise convolutions (``groups > 1``) are skipped
    to preserve architectural consistency.

    Parameters
    ----------
    model:
        Source model.
    amount:
        Fraction of channels to prune per layer.
    n:
        Norm order for channel ranking (1 = L1, 2 = L2).
    dim:
        Dimension to prune (0 = output channels, 1 = input channels).
    inplace / remove_reparam:
        Same semantics as :func:`apply_l1_unstructured_pruning`.

    Returns
    -------
    Pruned ``nn.Module``.
    """
    if not 0.0 <= amount < 1.0:
        raise ValueError(f"Pruning amount must be in [0.0, 1.0), got {amount}.")

    target = model if inplace else copy.deepcopy(model)
    pruned_layers = 0
    skipped_layers = 0
    for module in target.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            # Skip depthwise: each filter == one group, can't prune channels independently
            if isinstance(module, nn.Conv2d) and module.groups > 1:
                skipped_layers += 1
                continue
            prune.ln_structured(module, name="weight", amount=amount, n=n, dim=dim)
            if remove_reparam:
                prune.remove(module, "weight")
            pruned_layers += 1

    zeros, total, ratio = measure_sparsity(target)
    logger.info(
        "L%d structured pruning (amount=%.0f%%, dim=%d) on %d layers "
        "(%d depthwise skipped): sparsity=%.1f%%",
        n,
        amount * 100,
        dim,
        pruned_layers,
        skipped_layers,
        ratio * 100,
    )
    return target


def measure_sparsity(model: nn.Module) -> tuple[int, int, float]:
    """Compute zero-weight statistics across all Conv2d and Linear layers.

    Returns
    -------
    ``(zero_weights, total_weights, sparsity_ratio)``
        where ``sparsity_ratio`` is in ``[0.0, 1.0]``.
    """
    zero_count = 0
    total_count = 0
    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            weight = module.weight
            zero_count += int((weight == 0).sum().item())
            total_count += int(weight.numel())
    ratio = (zero_count / total_count) if total_count > 0 else 0.0
    return (zero_count, total_count, ratio)
