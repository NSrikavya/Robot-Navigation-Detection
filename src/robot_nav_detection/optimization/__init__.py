"""Optimization sub-package: quantization, pruning, benchmarking, ONNX export."""

from robot_nav_detection.optimization.benchmark import (
    BenchmarkResult,
    benchmark_module,
    format_benchmark_table,
    run_optimization_comparison,
)
from robot_nav_detection.optimization.pruning import (
    apply_l1_unstructured_pruning,
    apply_ln_structured_pruning,
    measure_sparsity,
)
from robot_nav_detection.optimization.quantization import (
    apply_dynamic_quantization,
    apply_half_precision,
    export_onnx,
    model_size_mb,
)

__all__ = [
    "BenchmarkResult",
    "apply_dynamic_quantization",
    "apply_half_precision",
    "apply_l1_unstructured_pruning",
    "apply_ln_structured_pruning",
    "benchmark_module",
    "export_onnx",
    "format_benchmark_table",
    "measure_sparsity",
    "model_size_mb",
    "run_optimization_comparison",
]
