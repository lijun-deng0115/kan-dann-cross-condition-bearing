#!/usr/bin/env python3
"""CWRU 12 kHz DE cross-load experiments (supplement Task 1).

Does not touch Paderborn data/raw, data/processed, or results/checkpoints.

  python scripts/run_cwru.py --download
  python scripts/run_cwru.py --train
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cwru import (
    CWRU_CSV,
    CWRU_METHODS,
    CWRU_RAW,
    CWRU_SEEDS,
    CWRU_TASKS,
    download_cwru,
    preprocess_all_cwru,
    raw_ready,
    run_cwru_suite,
)


def main() -> None:
    p = argparse.ArgumentParser(description="CWRU cross-load KAN-DANN experiments")
    p.add_argument("--download", action="store_true")
    p.add_argument("--preprocess", action="store_true")
    p.add_argument("--train", action="store_true")
    p.add_argument("--methods", nargs="+", default=None)
    p.add_argument("--tasks", nargs="+", default=None, choices=list(CWRU_TASKS))
    p.add_argument("--seeds", nargs="+", type=int, default=None)
    p.add_argument("--force-train", action="store_true")
    args = p.parse_args()

    do_all = not (args.download or args.preprocess or args.train)
    if args.download or do_all:
        print(f"Downloading CWRU 12 kHz DE mats -> {CWRU_RAW}", flush=True)
        missing = download_cwru()
        if missing:
            print("\nCWRU download incomplete. Put these files in data/cwru/raw/:", flush=True)
            for m in missing:
                print(f"  {m.name}", flush=True)
            print(
                "\nOfficial pages:\n"
                "  https://engineering.case.edu/bearingdatacenter/normal-baseline-data\n"
                "  https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data\n"
                "Direct URL pattern: https://engineering.case.edu/sites/default/files/<id>.mat\n",
                flush=True,
            )
            sys.exit(1)

    if not raw_ready():
        print(f"CWRU raw mats missing under {CWRU_RAW}. Run with --download first.", flush=True)
        sys.exit(1)

    if args.preprocess or do_all:
        preprocess_all_cwru()

    if args.train or do_all:
        run_cwru_suite(
            methods=args.methods or list(CWRU_METHODS),
            tasks=args.tasks or list(CWRU_TASKS),
            seeds=args.seeds or list(CWRU_SEEDS),
            skip_existing=not args.force_train,
        )
        print(f"\nCSV: {CWRU_CSV}", flush=True)


if __name__ == "__main__":
    main()
