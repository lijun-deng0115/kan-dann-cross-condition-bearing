#!/usr/bin/env python3
"""Run revision experiments with raw-record-grouped splits.

Examples:
  python -u scripts/run_record_grouped.py --suite main --tasks A --seeds 42
  python -u scripts/run_record_grouped.py --suite main
  python -u scripts/run_record_grouped.py --suite factorial
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config as C
from src.experiment import run_experiment
from src.protocol import PROTOCOL_VERSION, RunConfig, suite_root
from src.results_pipeline import pipeline_aggregate


SUITES = {
    "main": ("record_grouped_main", list(C.EXTRA_METHODS)),
    "factorial": (
        "record_grouped_factorial",
        ["source_mlp_matched", "cdan_multilinear_kan", "cdan_multilinear_mlp_matched"],
    ),
}


def _processed_ready() -> bool:
    required = ("X.npy", "y.npy", "record_id.npy", "records.json")
    return all(
        (C.DATA_PROCESSED / condition / name).exists()
        for condition in C.CONDITIONS
        for name in required
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Paderborn record-grouped revision sweep")
    parser.add_argument("--suite", choices=sorted(SUITES), required=True)
    parser.add_argument("--methods", nargs="+", choices=C.ALL_METHODS)
    parser.add_argument("--tasks", nargs="+", choices=list(C.TASKS), default=list(C.TASKS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(C.PAPER_SEEDS))
    parser.add_argument("--force-train", action="store_true")
    args = parser.parse_args()

    if not _processed_ready():
        raise FileNotFoundError(
            f"Record-aware processed data are incomplete under {C.DATA_PROCESSED}. "
            "Run python -u scripts/preprocess.py first."
        )

    suite, defaults = SUITES[args.suite]
    methods = args.methods or defaults
    total = len(methods) * len(args.tasks) * len(args.seeds)
    completed = 0
    for seed in args.seeds:
        for task in args.tasks:
            for method in methods:
                completed += 1
                cfg = RunConfig(
                    method=method,
                    task=task,
                    split_seed=seed,
                    train_seed=seed,
                    experiment_suite=suite,
                    experiment_family="multi_split",
                    split_strategy="record_grouped",
                )
                print(f"[{completed}/{total}] {cfg.tag()}", flush=True)
                run_experiment(cfg, force_train=args.force_train)

    pipeline_aggregate(PROTOCOL_VERSION, experiment_suite=suite)
    print(f"Results saved under {suite_root(suite)}", flush=True)


if __name__ == "__main__":
    main()
