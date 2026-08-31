#!/usr/bin/env python3
"""Plot paired per-seed incremental effects from completed globalnorm results."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.protocol import PROTOCOL_VERSION, protocol_figures, protocol_logs

TASKS = ("A", "B", "C")
BASELINES = ("source_kan", "dann_fc", "dann_mlp_matched")
LABELS = {"source_kan": "Source-KAN", "dann_fc": "DANN-FC", "dann_mlp_matched": "Matched MLP-DANN"}
COLORS = {"source_kan": "#4C78A8", "dann_fc": "#F58518", "dann_mlp_matched": "#54A24B"}


def paired_test(delta: np.ndarray) -> dict:
    out = {"n": int(delta.size), "mean": float(delta.mean()), "p_ttest": None, "p_wilcoxon": None}
    if delta.size < 2:
        return out
    try:
        from scipy import stats
        out["p_ttest"] = float(stats.ttest_1samp(delta, 0.0).pvalue)
        try:
            out["p_wilcoxon"] = float(stats.wilcoxon(delta).pvalue)
        except ValueError:
            out["p_wilcoxon"] = float("nan")
    except ImportError:
        pass
    return out


def load_rows(path: Path) -> dict[tuple[str, str], dict[int, float]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = {}
    for row in data:
        if row.get("experiment_suite") == "main_multisplit":
            rows[(row["method"], row["task"])] = {
                int(x["train_seed"]): float(x["target_acc"]) for x in row.get("per_seed", [])
            }
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    summary = args.summary or (protocol_logs(PROTOCOL_VERSION, "main_multisplit") / "summary_main_multisplit.json")
    out_dir = args.out_dir or protocol_figures(PROTOCOL_VERSION, "main_multisplit")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = load_rows(summary)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5), sharey=True)
    report = {"protocol_version": PROTOCOL_VERSION, "comparisons": {}}
    for ax, task in zip(axes, TASKS):
        ref = rows.get(("kan_dann", task))
        if not ref or len(ref) != 8:
            raise ValueError(f"Expected 8 KAN-DANN seeds for Task {task}")
        for xpos, baseline in enumerate(BASELINES):
            base = rows.get((baseline, task))
            if not base or set(base) != set(ref):
                raise ValueError(f"Missing paired {baseline} results for Task {task}")
            seeds = sorted(ref)
            delta = np.array([ref[s] - base[s] for s in seeds], dtype=float)
            report["comparisons"][f"kan_dann_vs_{baseline}_task{task}"] = paired_test(delta)
            try:
                from scipy import stats
                err = float(stats.t.ppf(0.975, len(delta) - 1) * delta.std(ddof=1) / np.sqrt(len(delta)))
            except ImportError:
                err = float(1.96 * delta.std(ddof=1) / np.sqrt(len(delta)))
            jitter = np.linspace(-0.09, 0.09, len(delta))
            ax.scatter(xpos + jitter, delta * 100, s=22, color=COLORS[baseline], alpha=0.65,
                       edgecolors="white", linewidths=0.35)
            ax.errorbar(xpos, delta.mean() * 100, yerr=err * 100, fmt="o", color="#222222",
                        markersize=5, capsize=4, linewidth=1.2, zorder=4)
        ax.axhline(0, color="#555555", linewidth=0.8)
        ax.set_title(f"Task {task}")
        ax.set_xticks(range(3), [LABELS[x] for x in BASELINES], rotation=25, ha="right")
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("KAN-DANN target accuracy difference (percentage points)")
    fig.suptitle("Task-dependent incremental effect of KAN-DANN", y=1.02, fontsize=13)
    fig.text(0.5, -0.04, "Dots: paired train seeds; point and whisker: mean and 95% CI", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_incremental_contribution.png", dpi=600, bbox_inches="tight")
    fig.savefig(out_dir / "fig_incremental_contribution.eps", format="eps", bbox_inches="tight")
    (out_dir / "incremental_contribution_stats.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Figure -> {out_dir / 'fig_incremental_contribution.png'}")
    print(f"Stats  -> {out_dir / 'incremental_contribution_stats.json'}")


if __name__ == "__main__":
    main()
