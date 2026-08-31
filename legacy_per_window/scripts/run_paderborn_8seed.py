#!/usr/bin/env python3
"""Paderborn 8-seed sweep under protocol uda_srcval_per_window.

Outputs go to results/uda_srcval_per_window/main_multisplit/ (does not touch other suites).

  python -u scripts/run_paderborn_8seed.py
  python -u scripts/run_paderborn_8seed.py --force-train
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

PAPER_SEEDS = list(C.PAPER_SEEDS)
SUITE = "main_multisplit"


def _processed_ready() -> bool:
    return all((C.DATA_PROCESSED / cond / "X.npy").exists() for cond in C.CONDITIONS)


def run_paderborn_8seed(
    methods: list[str] | None = None,
    tasks: list[str] | None = None,
    train_seeds: list[int] | None = None,
    split_seed: int | None = None,
    force_train: bool = False,
) -> list[dict]:
    methods = methods or list(C.EXTRA_METHODS)
    tasks = tasks or list(C.TASKS)
    train_seeds = train_seeds or list(PAPER_SEEDS)
    rows: list[dict] = []
    total = len(methods) * len(tasks) * len(train_seeds)
    k = 0
    for ts in train_seeds:
        ss = split_seed if split_seed is not None else ts
        for task in tasks:
            for method in methods:
                k += 1
                cfg = RunConfig(
                    method=method,
                    task=task,
                    split_seed=ss,
                    train_seed=ts,
                    experiment_suite=SUITE,
                    experiment_family="multi_split",
                )
                print(f"[{k}/{total}] {cfg.tag()}", flush=True)
                rows.append(run_experiment(cfg, force_train=force_train))
    pipeline_aggregate(PROTOCOL_VERSION, experiment_suite=SUITE)
    print(f"Results under {suite_root(SUITE)}", flush=True)
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description="Paderborn 8-seed (uda_srcval_per_window)")
    p.add_argument("--methods", nargs="+", default=None)
    p.add_argument("--tasks", nargs="+", default=None, choices=list(C.TASKS))
    p.add_argument("--seeds", nargs="+", type=int, default=None, help="train seeds")
    p.add_argument("--split-seed", type=int, default=None, help="fixed split; default=each train seed")
    p.add_argument("--force-train", action="store_true")
    args = p.parse_args()

    if not _processed_ready():
        raise FileNotFoundError(f"data/processed incomplete under {C.DATA_PROCESSED}")

    run_paderborn_8seed(
        methods=args.methods,
        tasks=args.tasks,
        train_seeds=args.seeds,
        split_seed=args.split_seed,
        force_train=args.force_train,
    )


if __name__ == "__main__":
    main()
