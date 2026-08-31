from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config as C
from src.train import run_train


def main():
    p = argparse.ArgumentParser(description="Train one method on one transfer task")
    p.add_argument("--method", required=True, choices=C.ALL_METHODS)
    p.add_argument("--task", required=True, choices=list(C.TASKS))
    p.add_argument("--seed", type=int, default=C.SEED, help="sets both split_seed and train_seed")
    p.add_argument("--split-seed", type=int, default=None)
    p.add_argument("--train-seed", type=int, default=None)
    p.add_argument("--epochs", type=int, default=C.EPOCHS)
    p.add_argument("--lr", type=float, default=C.LR)
    p.add_argument("--force-train", action="store_true")
    p.add_argument(
        "--experiment-suite",
        default="single_run",
        choices=["main_multisplit", "fixed_split_stability", "kan_sensitivity", "single_run", "short_validation"],
    )
    p.add_argument(
        "--experiment-family",
        default="multi_split",
        choices=["multi_split", "fixed_split"],
    )
    args = p.parse_args()
    run_train(
        args.method,
        args.task,
        seed=args.seed,
        split_seed=args.split_seed,
        train_seed=args.train_seed,
        epochs=args.epochs,
        lr=args.lr,
        force_train=args.force_train,
        experiment_suite=args.experiment_suite,
        experiment_family=args.experiment_family,
    )


if __name__ == "__main__":
    main()
