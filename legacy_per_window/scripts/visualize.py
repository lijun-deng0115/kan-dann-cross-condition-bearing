from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config as C
from src.visualize import dump_figures


def main():
    p = argparse.ArgumentParser(description="t-SNE / confusion / curves, or paper figure set")
    p.add_argument("--paper", action="store_true", help="build architecture / ablation / tables from json")
    p.add_argument("--method", default=None)
    p.add_argument("--task", default=None, choices=list(C.TASKS))
    p.add_argument("--seed", type=int, default=C.SEED)
    args = p.parse_args()
    if args.paper:
        from src.paper_figures import generate_all
        generate_all()
        return
    if not args.method or not args.task:
        p.error("--method and --task are required unless --paper is set")
    dump_figures(args.method, args.task, args.seed)


if __name__ == "__main__":
    main()
