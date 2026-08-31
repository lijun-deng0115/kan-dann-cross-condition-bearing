from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.preprocess import preprocess_all


def main():
    p = argparse.ArgumentParser(description="Paderborn .mat -> windowed .npy")
    p.add_argument("--raw", type=str, default=None, help="raw .mat root (default data/raw)")
    p.add_argument("--out", type=str, default=None, help="processed root (default data/processed)")
    args = p.parse_args()
    preprocess_all(args.raw, args.out)


if __name__ == "__main__":
    main()
