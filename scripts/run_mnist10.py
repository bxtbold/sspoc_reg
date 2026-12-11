#!/usr/bin/env python3
"""Run the 5-seed MNIST 10-Class SSPOC benchmark and k=40 corruption robustness suite."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from sspoc_reg.evaluate import run_experiment, run_robustness_benchmark
from sspoc_reg.utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the MNIST 10-Class SSPOC benchmark and robustness suite.")
    parser.add_argument("--config", type=Path, default=Path("configs/mnist10.yaml"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/mnist10_report"))
    parser.add_argument("--skip-benchmark", action="store_true", help="Skip the multi-budget clean benchmark.")
    parser.add_argument("--skip-robustness", action="store_true", help="Skip the k=40 corruption robustness benchmark.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if not args.skip_benchmark:
        run_experiment(cfg, output_dir=args.out_dir / "benchmark")
    if not args.skip_robustness:
        run_robustness_benchmark(cfg, output_dir=args.out_dir / "robustness_k40")
    print(f"Done! Outputs saved under {args.out_dir}")


if __name__ == "__main__":
    main()
