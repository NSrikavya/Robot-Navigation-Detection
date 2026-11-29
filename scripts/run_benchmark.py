"""Run the full edge-optimization benchmark and save a Markdown report.

Usage
-----
    python scripts/run_benchmark.py [--runs 100] [--warmup 20] [--output outputs/benchmark.md]

The script instantiates the detector configured in ``configs/default.yaml``,
exercises three variants (baseline, pruned, quantized) on CPU (and CUDA if
available), and writes a GFM Markdown table to ``--output``.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")

from robot_nav_detection.config import load_config
from robot_nav_detection.detection.backends import create_detector
from robot_nav_detection.optimization.benchmark import (
    format_benchmark_table,
    run_optimization_comparison,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Edge optimization benchmark")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--pruning", type=float, default=0.30)
    parser.add_argument("--output", default="outputs/benchmark.md")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    detector = create_detector(config)
    module = detector.get_torch_module()

    if module is None:
        raise RuntimeError(
            "Selected backend does not expose a PyTorch module for benchmarking. "
            "Use backend='tiny' or backend='torchvision'."
        )

    results = run_optimization_comparison(
        module,
        input_shape=(1, 3, *config.detector.input_size),
        pruning_amount=args.pruning,
        warmup=args.warmup,
        runs=args.runs,
    )

    table = format_benchmark_table(results)
    print(table)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "# Edge Optimization Benchmark\n\n"
        f"Backend: `{config.detector.backend}` | "
        f"Model: `{config.detector.model_name}` | "
        f"Input: `{config.detector.input_size}` | "
        f"Pruning: `{int(args.pruning * 100)}%` | "
        f"Runs: `{args.runs}`\n\n"
        + table
        + "\n",
        encoding="utf-8",
    )
    print(f"\nReport saved to {out}")


if __name__ == "__main__":
    main()
