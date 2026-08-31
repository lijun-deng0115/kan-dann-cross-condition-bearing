#!/usr/bin/env python3
"""Fixed split_seed stability experiment (Task A default, >=15 train seeds).

  python scripts/run_fixed_split_stability.py
  python scripts/run_fixed_split_stability.py --force-train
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
from src.protocol import PROTOCOL_VERSION, RunConfig, metadata_matches, suite_root
from src.results_pipeline import pipeline_aggregate, write_runs_csv
from src.stats import stability_report
from src.utils import load_json, save_json

SUITE = "fixed_split_stability"


def main() -> None:
    p = argparse.ArgumentParser(description="Fixed-split stability (split_seed=42)")
    p.add_argument("--task", default="A", choices=list(C.TASKS))
    p.add_argument("--split-seed", type=int, default=C.FIXED_SPLIT_SEED)
    p.add_argument("--train-seeds", nargs="+", type=int, default=list(C.STABILITY_TRAIN_SEEDS))
    p.add_argument("--methods", nargs="+", default=list(C.STABILITY_METHODS))
    p.add_argument("--force-train", action="store_true")
    p.add_argument("--skip-existing", action="store_true", default=True)
    args = p.parse_args()
    force = args.force_train
    skip = args.skip_existing and not force

    root = suite_root(SUITE)
    out_dir = root / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    jobs = [(m, ts) for ts in args.train_seeds for m in args.methods]
    total = len(jobs)
    for k, (method, ts) in enumerate(jobs, 1):
        cfg = RunConfig(
            method=method,
            task=args.task,
            split_seed=args.split_seed,
            train_seed=ts,
            experiment_suite=SUITE,
            experiment_family="fixed_split",
        )
        ckpt, logj, _ = cfg.paths()
        if skip and ckpt.exists() and logj.exists():
            data = load_json(logj)
            if metadata_matches(data, cfg):
                rows.append(data)
                print(f"[{k}/{total}] skip {cfg.tag()}", flush=True)
                continue
        print(f"[{k}/{total}] train {cfg.tag()}", flush=True)
        rows.append(run_experiment(cfg, force_train=force))

    per_seed_path = out_dir / f"stability_task{args.task}_split{args.split_seed}_runs.json"
    save_json(rows, per_seed_path)
    write_runs_csv(rows, out_dir / f"stability_task{args.task}_split{args.split_seed}_runs.csv")

    try:
        report = stability_report(rows, args.methods, reference="kan_dann")
    except ImportError as e:
        report = {
            "aggregate": __import__("src.stats", fromlist=["aggregate_by_method"]).aggregate_by_method(rows),
            "paired_vs_reference": {"error": str(e)},
        }

    report_path = out_dir / f"stability_task{args.task}_split{args.split_seed}_stats.json"
    save_json(report, report_path)
    pipeline_aggregate(PROTOCOL_VERSION, experiment_suite=SUITE)

    print(f"\nWrote {per_seed_path}", flush=True)
    print(f"Wrote {report_path}", flush=True)
    print("\n===== Stability aggregate (target acc) =====", flush=True)
    for m, info in report.get("aggregate", {}).items():
        print(
            f"{m:20s} n={info['n']:2d}  {info['mean']*100:6.2f} ± {info['std']*100:.2f}  "
            f"95% CI [{info['ci95_low']*100:.2f}, {info['ci95_high']*100:.2f}]",
            flush=True,
        )


if __name__ == "__main__":
    main()
