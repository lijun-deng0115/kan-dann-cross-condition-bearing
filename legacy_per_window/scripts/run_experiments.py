"""Run comparison + ablation under protocol uda_srcval_per_window."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config as C
from src.experiment import run_experiment
from src.protocol import PROTOCOL_VERSION, RunConfig, VALID_EXPERIMENT_SUITES, suite_root
from src.results_pipeline import pipeline_aggregate
from src.utils import save_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--methods", nargs="+", default=C.METHODS)
    p.add_argument("--tasks", nargs="+", default=list(C.TASKS))
    p.add_argument("--seeds", nargs="+", type=int, default=[C.SEED])
    p.add_argument("--split-seed", type=int, default=None)
    p.add_argument("--epochs", type=int, default=C.EPOCHS)
    p.add_argument("--experiment-suite", default="single_run", choices=list(VALID_EXPERIMENT_SUITES))
    p.add_argument(
        "--experiment-family",
        default="multi_split",
        choices=["multi_split", "fixed_split"],
    )
    p.add_argument("--ablation", action="store_true")
    p.add_argument("--force-train", action="store_true")
    args = p.parse_args()

    methods = C.ABLATIONS if args.ablation else args.methods
    rows = []
    total = len(methods) * len(args.tasks) * len(args.seeds)
    k = 0
    for ts in args.seeds:
        ss = args.split_seed if args.split_seed is not None else ts
        for task in args.tasks:
            for method in methods:
                k += 1
                cfg = RunConfig(
                    method=method,
                    task=task,
                    split_seed=ss,
                    train_seed=ts,
                    epochs=args.epochs,
                    experiment_suite=args.experiment_suite,
                    experiment_family=args.experiment_family,
                )
                print(f"[{k}/{total}] {cfg.tag()}", flush=True)
                rows.append(run_experiment(cfg, force_train=args.force_train))

    suite = args.experiment_suite
    out = suite_root(suite) / "logs" / ("ablation_runs.json" if args.ablation else "comparison_runs.json")
    save_json(rows, out)
    pipeline_aggregate(PROTOCOL_VERSION, experiment_suite=suite)
    print(f"\nWrote {out} and aggregated tables under {suite_root(suite)}", flush=True)


if __name__ == "__main__":
    main()
