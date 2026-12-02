#!/usr/bin/env python3
"""Create paired interaction and split-sensitivity tables after revision runs."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config as C
from src.protocol import PROTOCOL_VERSION, protocol_root
from src.results_pipeline import load_run_jsons


def _rows(suite: str) -> list[dict]:
    return load_run_jsons(
        protocol_version=PROTOCOL_VERSION,
        experiment_suite=suite,
    )


def _historical_rows() -> list[dict]:
    rows = _rows("main_multisplit")
    if rows:
        return rows
    published = C.REPO_ROOT / "results" / "globalnorm" / "all_runs_main_multisplit.csv"
    if not published.exists():
        raise FileNotFoundError(
            "Historical per-seed runs were not found in protocol logs or "
            f"the published CSV: {published}"
        )
    with open(published, newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["train_seed"] = int(row.get("train_seed") or row["seed"])
        row["target_acc"] = float(row["target_acc"])
    return rows


def _index(rows: list[dict]) -> dict[tuple[str, str, int], dict]:
    return {
        (row["method"], row["task"], int(row["train_seed"])): row
        for row in rows
    }


def _paired_stats(values: list[float]) -> dict:
    x = np.asarray(values, dtype=float)
    n = len(x)
    if n < 2:
        raise ValueError("paired inference requires at least two seeds")
    sem = stats.sem(x)
    half = float(stats.t.ppf(0.975, n - 1) * sem)
    t_result = stats.ttest_1samp(x, popmean=0.0)
    try:
        w_result = stats.wilcoxon(x, alternative="two-sided", zero_method="wilcox")
        wilcoxon_p = float(w_result.pvalue)
    except ValueError:
        wilcoxon_p = 1.0
    return {
        "n_seeds": n,
        "mean_pp": float(x.mean() * 100.0),
        "std_pp": float(x.std(ddof=1) * 100.0),
        "ci95_low_pp": float((x.mean() - half) * 100.0),
        "ci95_high_pp": float((x.mean() + half) * 100.0),
        "paired_t_p": float(t_result.pvalue),
        "wilcoxon_p": wilcoxon_p,
    }


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"no rows produced for {path.name}")
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def interaction_table(main: list[dict], factorial: list[dict]) -> list[dict]:
    idx = _index(main + factorial)
    pairs = {
        "DANN": ("kan_dann", "source_kan", "dann_mlp_matched", "source_mlp_matched"),
        "CDAN-multilinear": (
            "cdan_multilinear_kan", "source_kan",
            "cdan_multilinear_mlp_matched", "source_mlp_matched",
        ),
    }
    out = []
    for task in C.TASKS:
        for alignment, methods in pairs.items():
            values = []
            for seed in C.PAPER_SEEDS:
                keys = [(method, task, seed) for method in methods]
                missing = [key for key in keys if key not in idx]
                if missing:
                    raise ValueError(f"missing factorial runs: {missing}")
                k_aligned, k_source, m_aligned, m_source = (idx[key]["target_acc"] for key in keys)
                values.append((k_aligned - k_source) - (m_aligned - m_source))
            out.append({"task": task, "alignment": alignment, **_paired_stats(values)})
    return out


def split_sensitivity_table(grouped: list[dict], historical: list[dict]) -> list[dict]:
    new_idx, old_idx = _index(grouped), _index(historical)
    out = []
    for method in C.EXTRA_METHODS:
        for task in C.TASKS:
            values = []
            for seed in C.PAPER_SEEDS:
                key = (method, task, seed)
                if key not in new_idx or key not in old_idx:
                    raise ValueError(f"missing paired new/old run: {key}")
                values.append(float(old_idx[key]["target_acc"]) - float(new_idx[key]["target_acc"]))
            out.append({"method": method, "task": task, **_paired_stats(values)})
    return out


def main() -> None:
    grouped = _rows("record_grouped_main")
    factorial = _rows("record_grouped_factorial")
    historical = _historical_rows()
    out_dir = protocol_root(PROTOCOL_VERSION) / "record_grouped_analysis"
    _write(out_dir / "interaction_effects.csv", interaction_table(grouped, factorial))
    _write(out_dir / "split_sensitivity.csv", split_sensitivity_table(grouped, historical))
    print(f"Revision analysis tables saved under {out_dir}", flush=True)


if __name__ == "__main__":
    main()
