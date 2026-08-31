#!/usr/bin/env python3
"""KAN hyperparameter sensitivity on Task A (fixed split_seed, no test-based selection).

  python scripts/run_kan_sensitivity.py
  python scripts/run_kan_sensitivity.py --force-train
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
from src.results_pipeline import aggregate_multiseed_runs, pipeline_aggregate, write_runs_csv
from src.utils import save_json

SUITE = "kan_sensitivity"


def main() -> None:
    p = argparse.ArgumentParser(description="KAN grid/order sensitivity (Task A)")
    p.add_argument("--task", default="A", choices=list(C.TASKS))
    p.add_argument("--split-seed", type=int, default=C.FIXED_SPLIT_SEED)
    p.add_argument("--train-seeds", nargs="+", type=int, default=list(C.KAN_SENSITIVITY_SEEDS))
    p.add_argument("--grids", nargs="+", type=int, default=list(C.KAN_SENSITIVITY_GRIDS))
    p.add_argument("--orders", nargs="+", type=int, default=list(C.KAN_SENSITIVITY_ORDERS))
    p.add_argument("--force-train", action="store_true")
    args = p.parse_args()

    out_dir = suite_root(SUITE) / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    jobs = []
    for grid in args.grids:
        for order in args.orders:
            for ts in args.train_seeds:
                jobs.append((grid, order, ts))

    total = len(jobs)
    for k, (grid, order, ts) in enumerate(jobs, 1):
        cfg = RunConfig(
            method="kan_dann",
            task=args.task,
            split_seed=args.split_seed,
            train_seed=ts,
            kan_grid=grid,
            kan_order=order,
            experiment_suite=SUITE,
            experiment_family="fixed_split",
        )
        is_default = grid == C.KAN_GRID and order == C.KAN_SPLINE_ORDER
        label = " (DEFAULT)" if is_default else ""
        print(f"[{k}/{total}] kan_dann grid={grid} order={order} train={ts}{label}", flush=True)
        rows.append(run_experiment(cfg, force_train=args.force_train))

    save_json(rows, out_dir / f"kan_sensitivity_task{args.task}_runs.json")
    write_runs_csv(rows, out_dir / f"kan_sensitivity_task{args.task}_runs.csv")
    agg = aggregate_multiseed_runs(rows)
    save_json(agg, out_dir / f"kan_sensitivity_task{args.task}_summary.json")
    pipeline_aggregate(PROTOCOL_VERSION, experiment_suite=SUITE)

    print("\n===== KAN sensitivity (target acc) =====", flush=True)
    for r in agg:
        default = r["kan_grid"] == C.KAN_GRID and r["kan_order"] == C.KAN_SPLINE_ORDER
        tag = " [DEFAULT]" if default else ""
        print(
            f"grid={r['kan_grid']} order={r['kan_order']}{tag}  "
            f"n={r['n_seeds']}  {r['mean_target_acc']*100:.2f} ± {r['std_target_acc']*100:.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
