#!/usr/bin/env python3
"""Parameter check + optional short train (Aliyun validation only)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config as C
from src.experiment import run_experiment
from src.protocol import RunConfig, suite_root
from src.models import build_model, count_params, kan_dann_param_count, matched_mlp_param_info

SHORT_METHODS = [
    "dann_fc_ln",
    "dann_mlp_matched",
    "cdan_concat",
    "cdan_multilinear",
    "deep_coral",
    "kan_dann",
]
SUITE = "short_validation"


def print_params() -> None:
    ref = kan_dann_param_count(C.NUM_CLASSES)
    print(f"kan_dann reference params: {ref:,}", flush=True)
    for method in SHORT_METHODS:
        n = count_params(build_model(method, C.NUM_CLASSES))
        print(f"  {method:20s}  params={n:,}  delta={(n-ref)/ref*100:+.3f}%", flush=True)
    print(f"matched_mlp_info: {matched_mlp_param_info()}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=None, help="if set, run short trains for N epochs")
    args = p.parse_args()
    print_params()
    if args.epochs is None:
        print("\nParams OK. Use --epochs N for short runs.", flush=True)
        return
    for method in SHORT_METHODS:
        cfg = RunConfig(
            method=method,
            task="A",
            split_seed=42,
            train_seed=42,
            epochs=args.epochs,
            experiment_suite=SUITE,
            experiment_family="fixed_split",
        )
        print(f"\nShort train: {cfg.tag()}", flush=True)
        run_experiment(cfg, force_train=True)
    print(f"\nShort validation outputs -> {suite_root(SUITE)}", flush=True)


if __name__ == "__main__":
    main()
