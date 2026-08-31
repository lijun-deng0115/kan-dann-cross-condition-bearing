#!/usr/bin/env python3
"""Task 2 baselines. Round 1: dann_tft only (TFT extractor + same DANN head).

Does not overwrite Paderborn results/checkpoints.

  python -u scripts/run_baselines.py --methods dann_tft
  python -u scripts/run_baselines.py --methods dann_tft --datasets paderborn
  python -u scripts/run_baselines.py --methods dann_tft --datasets cwru
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baselines import NEW_METHODS, SEEDS, run_baselines


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--methods", nargs="+", default=list(NEW_METHODS))
    p.add_argument("--datasets", nargs="+", default=["paderborn", "cwru"], choices=["paderborn", "cwru"])
    p.add_argument("--seeds", nargs="+", type=int, default=None)
    p.add_argument("--force-train", action="store_true")
    args = p.parse_args()
    run_baselines(
        methods=args.methods,
        datasets=args.datasets,
        seeds=args.seeds or list(SEEDS),
        skip_existing=not args.force_train,
    )


if __name__ == "__main__":
    main()
