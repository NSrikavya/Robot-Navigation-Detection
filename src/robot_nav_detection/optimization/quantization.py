"""Quantization and edge-export utilities (INT8 dynamic, FP16, ONNX).

Optimization hierarchy for edge robotics
-----------------------------------------
1. **Dynamic INT8 quantization** – post-training, CPU-only, targets Linear
   layers.  Zero accuracy impact in most detection models; latency gains depend
   on the fraction of FLOPS in Linear vs Conv layers.

2. **FP16 (half-precision)** – GPU and modern CPU (AVX-512 FP16) friendly.
   Weight storage is halved with negligible accuracy loss.

3. **ONNX export** – device-agnostic interchange for TensorRT, ONNX Runtime,
   and CoreML deployment.  Constant folding and opset 17 are applied by default.

Usage example::

    from robot_nav_detection.optimization.quantization import (
        apply_dynamic_quantization, export_onnx, model_size_mb,
    )
    q_model = apply_dynamic_quantization(my_model)
    print(f"Quantized size: {model_size_mb(q_model):.2f} MB")
    export_onnx(my_model, (1, 3, 320, 320), "outputs/model.onnx")
"""

from __future__ import annotations

import copy
import io
import logging
from pathlib import Path

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def apply_dynamic_quantization(
    model: nn.Module,
    dtype: torch.dtype = torch.qint8,
    quantize_layers: set[type[nn.Module]] | None = None,
) -> nn.Module:
    """Apply post-training dynamic quantization for CPU-only INT8 inference.

    Dynamic quantization computes activation scale factors at runtime, so no
    calibration dataset is needed.  It targets ``nn.Linear`` by default;
    ``nn.LSTM`` and ``nn.GRU`` can be added when present.

    Parameters
    ----------
    model:
        Floating-point model to quantize.  A deep copy is made – the original
        is not modified.
    dtype:
        Target weight dtype.  ``torch.qint8`` (default) or ``torch.float16``.
    quantize_layers:
        Layer types to quantize.  Defaults to ``{nn.Linear}``.

    Returns
    -------
    CPU-bound quantized ``nn.Module``.
    """
    layers = quantize_layers or {nn.Linear}
    cpu_model = copy.deepcopy(model).to("cpu").eval()

    # Support both legacy and new torch.ao namespace
    quantize_fn = getattr(getattr(torch, "ao", None), "quantization", None)
    if quantize_fn is not None:
        q_model = quantize_fn.quantize_dynamic(cpu_model, layers, dtype=dtype)
    else:
        q_model = torch.quantization.quantize_dynamic(cpu_model, layers, dtype=dtype)

    before_mb = model_size_mb(model)
    after_mb = model_size_mb(q_model)
    logger.info(
        "Dynamic INT8 quantization: %.2f MB → %.2f MB (%.1f%% reduction)",
        before_mb,
        after_mb,
        100.0 * (1.0 - after_mb / before_mb) if before_mb > 0 else 0.0,
    )
    return q_model


def apply_half_precision(model: nn.Module, device: str = "cuda") -> nn.Module:
    """Convert model weights to FP16 for GPU or modern accelerator inference.

    FP16 halves weight memory and can double throughput on CUDA Tensor Cores.
    Not all CPU platforms support FP16 natively – fallback to FP32 on old CPUs.

    Parameters
    ----------
    model:
        Source model.  A deep copy is made.
    device:
        Target device string (e.g. ``"cuda"``, ``"cuda:0"``).

    Returns
    -------
    FP16 ``nn.Module`` moved to *device*.
    """
    return copy.deepcopy(model).eval().half().to(device)


def model_size_mb(model: nn.Module) -> float:
    """Measure serialised PyTorch ``state_dict`` size in megabytes.

    This reflects in-memory weight storage, not on-disk file size with
    compression.  It is the standard metric used in the benchmark table.
    """
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell() / (1024.0 * 1024.0)


def model_param_count(model: nn.Module) -> int:
    """Return total number of learnable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def export_onnx(
    model: nn.Module,
    input_shape: tuple[int, int, int, int],
    output_path: str | Path,
    opset_version: int = 17,
    dynamic_batch: bool = True,
) -> Path:
    """Export a PyTorch module to ONNX format for TensorRT / ONNX Runtime.

    The export uses ``do_constant_folding=True`` to merge constant sub-graphs
    and reduce runtime overhead.  Dynamic batch axes are enabled by default to
    support variable batch sizes at inference time.

    Parameters
    ----------
    model:
        Module to export.  A CPU copy is used to avoid CUDA-specific ops.
    input_shape:
        Dummy input shape ``(B, C, H, W)`` used for tracing.
    output_path:
        Destination ``.onnx`` file path.
    opset_version:
        ONNX opset version (17 is well-supported by TensorRT 8.6+).
    dynamic_batch:
        Register the batch dimension as dynamic so the exported model accepts
        any batch size at runtime.

    Returns
    -------
    Resolved ``Path`` to the exported ONNX file.

    Raises
    ------
    ImportError
        If the ``onnx`` package is not installed.
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cpu_model = copy.deepcopy(model).to("cpu").eval()
    dummy = torch.randn(*input_shape, dtype=torch.float32)

    dynamic_axes: dict[str, dict[int, str]] = {}
    if dynamic_batch:
        dynamic_axes = {"images": {0: "batch"}, "predictions": {0: "batch"}}

    torch.onnx.export(
        cpu_model,
        dummy,
        str(out),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["images"],
        output_names=["predictions"],
        dynamic_axes=dynamic_axes,
    )
    logger.info("ONNX model exported to %s (%s)", out, _human_size(out.stat().st_size))
    return out


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _human_size(n_bytes: int) -> str:
    if n_bytes >= 1 << 20:
        return f"{n_bytes / (1 << 20):.1f} MB"
    if n_bytes >= 1 << 10:
        return f"{n_bytes / (1 << 10):.1f} KB"
    return f"{n_bytes} B"
