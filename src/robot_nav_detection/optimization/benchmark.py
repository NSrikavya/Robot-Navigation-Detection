"""CPU and GPU inference latency, FPS, and before-vs-after comparison.

Benchmark methodology
---------------------
1. **Warmup phase** – run ``warmup`` forward passes without timing to fill
   CUDA cache, JIT-compile kernels, and stabilise CPU frequency scaling.
2. **Measurement phase** – ``runs`` timed forward passes; CUDA synchronisation
   is inserted for GPU to get wall-clock not kernel-enqueue time.
3. **Variants compared** at each device level:
   - ``baseline_fp32`` – original weights, full precision.
   - ``pruned_l1_Xpct`` – L1-unstructured pruned at ``pruning_amount``.
   - ``quantized_int8`` (CPU only) – dynamic INT8 via ``torch.ao.quantization``.
   - ``quantized_fp16`` (CUDA only) – FP16 weights and activations.

The table produced by ``format_benchmark_table`` can be committed as a
Markdown artifact or printed directly to stdout.

Usage example::

    from robot_nav_detection.optimization.benchmark import (
        run_optimization_comparison, format_benchmark_table,
    )
    results = run_optimization_comparison(
        model, input_shape=(1, 3, 320, 320), warmup=20, runs=100
    )
    print(format_benchmark_table(results))
"""

from __future__ import annotations

import copy
import logging
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from robot_nav_detection.optimization.pruning import (
    apply_l1_unstructured_pruning,
    measure_sparsity,
)
from robot_nav_detection.optimization.quantization import (
    apply_dynamic_quantization,
    apply_half_precision,
    model_param_count,
    model_size_mb,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class BenchmarkResult:
    """Performance metrics for a single model variant on a target device."""

    variant: str
    """Human-readable variant name, e.g. ``baseline_fp32``."""
    device: str
    """Device string, e.g. ``cpu`` or ``cuda``."""
    fps: float
    """Frames per second (1000 / mean_latency_ms)."""
    latency_mean_ms: float
    """Mean forward-pass wall-clock time in milliseconds."""
    latency_p95_ms: float
    """95th-percentile latency in milliseconds (robustness metric)."""
    model_size_mb: float
    """Serialised ``state_dict`` size in megabytes."""
    sparsity_pct: float
    """Fraction of zeroed Conv2d/Linear weights as a percentage."""
    num_params: int = 0
    """Total learnable parameter count."""


@torch.inference_mode()
def benchmark_module(
    module: nn.Module,
    input_shape: tuple[int, int, int, int] = (1, 3, 320, 320),
    device: str = "cpu",
    warmup: int = 10,
    runs: int = 50,
    variant_name: str = "baseline",
    dtype: torch.dtype = torch.float32,
) -> BenchmarkResult:
    """Measure warmup-excluded latency and FPS for a PyTorch module.

    Parameters
    ----------
    module:
        Model to benchmark.  Moved to ``device`` internally.
    input_shape:
        Dummy input tensor shape ``(B, C, H, W)``.
    device:
        Target inference device (``"cpu"`` or ``"cuda"``).
    warmup:
        Forward passes before timing starts.
    runs:
        Timed forward passes.
    variant_name:
        Label used in the output table row.
    dtype:
        Input tensor dtype.  Use ``torch.float16`` for FP16 models.

    Returns
    -------
    :class:`BenchmarkResult` with latency statistics and model metadata.
    """
    target_device = torch.device(device)
    model = copy.deepcopy(module).to(target_device).eval()
    dummy = torch.randn(*input_shape, device=target_device, dtype=dtype)

    # Warmup – discard these timings
    for _ in range(warmup):
        model(dummy)
        if target_device.type == "cuda":
            torch.cuda.synchronize(target_device)

    latencies_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        model(dummy)
        if target_device.type == "cuda":
            torch.cuda.synchronize(target_device)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    p95_ms = float(np.percentile(arr, 95))
    fps = 1000.0 / mean_ms if mean_ms > 0.0 else 0.0

    _, _, sparsity = measure_sparsity(model)
    size_mb = model_size_mb(model)
    num_params = model_param_count(model)

    result = BenchmarkResult(
        variant=variant_name,
        device=device,
        fps=fps,
        latency_mean_ms=mean_ms,
        latency_p95_ms=p95_ms,
        model_size_mb=size_mb,
        sparsity_pct=sparsity * 100.0,
        num_params=num_params,
    )
    logger.info(
        "[%s @ %s] FPS=%.1f | mean=%.2f ms | p95=%.2f ms | size=%.2f MB | "
        "sparsity=%.1f%% | params=%d",
        variant_name,
        device,
        fps,
        mean_ms,
        p95_ms,
        size_mb,
        sparsity * 100.0,
        num_params,
    )
    return result


def run_optimization_comparison(
    model: nn.Module,
    input_shape: tuple[int, int, int, int] = (1, 3, 320, 320),
    devices: list[str] | None = None,
    pruning_amount: float = 0.30,
    warmup: int = 10,
    runs: int = 50,
) -> list[BenchmarkResult]:
    """Run before-vs-after benchmarks across baseline, pruned, and quantized variants.

    For each device in *devices*:
    * ``baseline_fp32`` – original weights.
    * ``pruned_l1_Xpct`` – L1-unstructured pruned at *pruning_amount*.
    * ``quantized_int8`` (CPU) or ``quantized_fp16`` (CUDA).

    Parameters
    ----------
    model:
        Model to benchmark.  Not modified.
    input_shape:
        Dummy input shape ``(B, C, H, W)``.
    devices:
        Devices to test.  Defaults to ``["cpu"]``; ``"cuda"`` is added when
        ``torch.cuda.is_available()``.
    pruning_amount:
        Fraction of weights to zero in the pruned variant.
    warmup / runs:
        Passed to :func:`benchmark_module`.

    Returns
    -------
    List of :class:`BenchmarkResult`, one per (variant × device) combination.
    """
    if devices is None:
        devices = ["cpu"]
        if torch.cuda.is_available():
            devices.append("cuda")

    results: list[BenchmarkResult] = []
    base = copy.deepcopy(model).eval()
    pruned = apply_l1_unstructured_pruning(base, amount=pruning_amount)

    pct_label = int(pruning_amount * 100)

    for dev in devices:
        # Baseline FP32
        results.append(
            benchmark_module(
                copy.deepcopy(base),
                input_shape=input_shape,
                device=dev,
                warmup=warmup,
                runs=runs,
                variant_name="baseline_fp32",
            )
        )
        # Pruned FP32
        results.append(
            benchmark_module(
                copy.deepcopy(pruned),
                input_shape=input_shape,
                device=dev,
                warmup=warmup,
                runs=runs,
                variant_name=f"pruned_l1_{pct_label}pct",
            )
        )
        # Device-specific quantization
        if dev == "cpu":
            q_model = apply_dynamic_quantization(copy.deepcopy(base))
            results.append(
                benchmark_module(
                    q_model,
                    input_shape=input_shape,
                    device="cpu",
                    warmup=warmup,
                    runs=runs,
                    variant_name="quantized_int8",
                )
            )
        elif dev.startswith("cuda"):
            fp16 = apply_half_precision(copy.deepcopy(base), device=dev)
            results.append(
                benchmark_module(
                    fp16,
                    input_shape=input_shape,
                    device=dev,
                    warmup=warmup,
                    runs=runs,
                    variant_name="quantized_fp16",
                    dtype=torch.float16,
                )
            )

    return results


def format_benchmark_table(results: list[BenchmarkResult]) -> str:
    """Format benchmark results as a GitHub-Flavored Markdown table.

    Columns: Variant | Device | FPS | Mean Latency | P95 Latency | Size | Sparsity | Params

    Returns
    -------
    Multi-line GFM table string ready for Markdown rendering.
    """
    header = (
        "| Variant | Device | FPS ↑ | Mean Latency (ms) ↓ | "
        "P95 Latency (ms) ↓ | Size (MB) ↓ | Sparsity (%) | Params |"
    )
    separator = "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"
    rows = [header, separator]
    for r in results:
        rows.append(
            f"| `{r.variant}` | {r.device} | {r.fps:.1f} | "
            f"{r.latency_mean_ms:.2f} | {r.latency_p95_ms:.2f} | "
            f"{r.model_size_mb:.3f} | {r.sparsity_pct:.1f}% | {r.num_params:,} |"
        )
    return "\n".join(rows)
