"""Generate IEEE-style paper figures from ablation_summary.json."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.paper_figures import generate_all


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--json", default=None, help="path to ablation_summary.json")
    p.add_argument("--out", default=None, help="output directory")
    args = p.parse_args()
    generate_all(args.json, args.out)


if __name__ == "__main__":
    main()
