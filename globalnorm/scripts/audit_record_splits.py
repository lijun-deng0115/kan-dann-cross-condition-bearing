#!/usr/bin/env python3
"""Validate every record-grouped paper split without training a model."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config as C
from src.dataset import compute_split_indices


def main() -> None:
    report = []
    for seed in C.PAPER_SEEDS:
        for task in C.TASKS:
            split = compute_split_indices(task, seed, split_strategy="record_grouped")
            row = {
                "task": task,
                "split_seed": seed,
                "actual_counts": split["actual_counts"],
                "split_audit": split["split_audit"],
            }
            report.append(row)
            counts = split["split_audit"]["record_counts"]
            windows = {
                key: value
                for key, value in split["actual_counts"].items()
                if key.startswith("actual_n_")
            }
            print(
                f"OK task={task} seed={seed} records={counts} "
                f"windows={windows}",
                flush=True,
            )
    out = C.DATA_PROCESSED / "record_grouped_split_audit.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=True), encoding="utf-8")
    print(f"All {len(report)} task/seed splits passed. Audit: {out}", flush=True)


if __name__ == "__main__":
    main()
