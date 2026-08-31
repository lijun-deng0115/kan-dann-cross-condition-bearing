"""Scan data/raw and report which bearings/conditions are present."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config as C
from src.preprocess import find_mat_files


def main():
    raw = C.DATA_RAW
    print(f"Scanning: {raw}\n")
    if not raw.exists():
        print("Folder does not exist. Create it and put .mat files there.")
        sys.exit(1)

    n_mat = len(list(raw.rglob("*.mat")))
    print(f"Found {n_mat} .mat files in total.\n")

    missing = []
    for cond in C.CONDITIONS:
        print(f"[{cond}]")
        for bearing in C.CLASS_MAP:
            files = find_mat_files(raw, bearing, cond)
            status = f"{len(files):3d} files" if files else "MISSING"
            print(f"  {bearing:6s}  {status}")
            if not files:
                missing.append(f"{bearing} / {cond}")
        print()

    if missing:
        print("Missing combinations:")
        for m in missing:
            print(f"  - {m}")
        print("\nPlace each bearing folder under data/raw/, e.g.")
        print("  data/raw/K001/N15_M07_F10_K001_1.mat")
        sys.exit(2)
    print("All 9 bearings x 4 conditions found. Next: python scripts/preprocess.py")


if __name__ == "__main__":
    main()
