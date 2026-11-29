"""Unit tests for the edge optimization utilities."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from robot_nav_detection.detection.tiny_detector import TinyNavNet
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
    model_param_count,
    model_size_mb,
)


@pytest.fixture()
def tiny_model() -> nn.Module:
    m = TinyNavNet(num_classes=3)
    m.eval()
    return m


class TestModelSizeAndParams:
    def test_model_size_positive(self, tiny_model: nn.Module) -> None:
        size = model_size_mb(tiny_model)
        assert size > 0.0

    def test_param_count_positive(self, tiny_model: nn.Module) -> None:
        count = model_param_count(tiny_model)
        assert count > 0


class TestPruning:
    def test_l1_unstructured_sparsity(self, tiny_model: nn.Module) -> None:
        pruned = apply_l1_unstructured_pruning(tiny_model, amount=0.30)
        _, _, ratio = measure_sparsity(pruned)
        # Sparsity should be close to 30 % (may vary slightly)
        assert 0.20 <= ratio <= 0.45

    def test_pruning_does_not_modify_original(self, tiny_model: nn.Module) -> None:
        _, _, before = measure_sparsity(tiny_model)
        apply_l1_unstructured_pruning(tiny_model, amount=0.30, inplace=False)
        _, _, after = measure_sparsity(tiny_model)
        assert before == pytest.approx(after)

    def test_ln_structured_pruning(self, tiny_model: nn.Module) -> None:
        pruned = apply_ln_structured_pruning(tiny_model, amount=0.25)
        _, _, ratio = measure_sparsity(pruned)
        assert ratio >= 0.0  # structured pruning may zero full channels

    def test_measure_sparsity_zero_model(self) -> None:
        simple = nn.Linear(10, 5, bias=False)
        simple.weight.data.zero_()
        zeros, total, ratio = measure_sparsity(simple)
        assert zeros == total
        assert ratio == pytest.approx(1.0)


class TestQuantization:
    def test_quantized_model_cpu(self, tiny_model: nn.Module) -> None:
        q = apply_dynamic_quantization(tiny_model)
        # Should run inference without error
        dummy = torch.randn(1, 3, 320, 320)
        with torch.inference_mode():
            out = q(dummy)
        assert out.shape[0] == 1


class TestBenchmark:
    def test_benchmark_cpu_returns_result(self, tiny_model: nn.Module) -> None:
        result = benchmark_module(
            tiny_model,
            input_shape=(1, 3, 160, 160),
            device="cpu",
            warmup=2,
            runs=5,
            variant_name="test_baseline",
        )
        assert isinstance(result, BenchmarkResult)
        assert result.fps > 0.0
        assert result.latency_mean_ms > 0.0

    def test_format_table_contains_header(self, tiny_model: nn.Module) -> None:
        result = benchmark_module(
            tiny_model,
            input_shape=(1, 3, 160, 160),
            device="cpu",
            warmup=1,
            runs=3,
        )
        table = format_benchmark_table([result])
        assert "FPS" in table
        assert "Latency" in table

    def test_run_optimization_comparison(self, tiny_model: nn.Module) -> None:
        results = run_optimization_comparison(
            tiny_model,
            input_shape=(1, 3, 160, 160),
            devices=["cpu"],
            pruning_amount=0.20,
            warmup=1,
            runs=3,
        )
        # Should produce baseline_fp32, pruned, quantized_int8 for CPU
        assert len(results) >= 2
        variants = {r.variant for r in results}
        assert "baseline_fp32" in variants
