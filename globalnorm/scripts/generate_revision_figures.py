#!/usr/bin/env python3
"""Generate publication-ready figures for the record-grouped revision."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent

TASK_TITLES = {
    "A": "Task A (speed)",
    "B": "Task B (torque)",
    "C": "Task C (radial force)",
}

METHOD_ORDER = [
    "source_kan",
    "kan_dann",
    "dann_fc",
    "dann_fc_ln",
    "dann_mlp_matched",
    "cdan_concat",
    "cdan_multilinear",
    "deep_coral",
    "kan_no_grl",
]

METHOD_LABELS = {
    "source_kan": "Source-only\nKAN",
    "kan_dann": "KAN-DANN",
    "dann_fc": "DANN-FC",
    "dann_fc_ln": "DANN-FC-LN",
    "dann_mlp_matched": "Matched\nMLP-DANN",
    "cdan_concat": "CDAN\n(concat)",
    "cdan_multilinear": "CDAN\n(multilinear)",
    "deep_coral": "Deep CORAL",
    "kan_no_grl": "KAN no GRL",
}

COLORS = [
    "#5B6770",
    "#0072B2",
    "#56B4E9",
    "#009E73",
    "#E69F00",
    "#CC79A7",
    "#D55E00",
    "#7A5195",
    "#8C8C8C",
]


def _first_existing(candidates: list[Path]) -> Path:
    for candidate in candidates:
        if candidate.exists():
            return candidate
    choices = "\n".join(str(path) for path in candidates)
    raise FileNotFoundError(f"None of the expected inputs exists:\n{choices}")


def _default_paths() -> dict[str, Path]:
    protocol = ROOT / "results" / "uda_srcval_globalnorm"
    public = REPO_ROOT / "results"
    return {
        "main": _first_existing([
            protocol / "record_grouped_main" / "tables" / "summary_record_grouped_main.csv",
            public / "record_grouped_main" / "tables" / "summary_record_grouped_main.csv",
        ]),
        "factorial": _first_existing([
            protocol / "record_grouped_factorial" / "tables" / "summary_record_grouped_factorial.csv",
            public / "record_grouped_factorial" / "tables" / "summary_record_grouped_factorial.csv",
        ]),
        "interaction": _first_existing([
            protocol / "record_grouped_analysis" / "interaction_effects.csv",
            public / "record_grouped_analysis" / "interaction_effects.csv",
        ]),
    }


def _apply_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 10,
        "xtick.labelsize": 8,
        "ytick.labelsize": 9,
        "legend.fontsize": 8,
        "figure.dpi": 150,
        "savefig.dpi": 600,
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
        "axes.unicode_minus": False,
    })


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        path = out_dir / f"{stem}.{suffix}"
        fig.savefig(path, dpi=600, bbox_inches="tight", facecolor="white")
        print(f"saved {path}")
    plt.close(fig)


def _value(df: pd.DataFrame, method: str, task: str, column: str = "mean_target_acc") -> float:
    rows = df[(df["method"] == method) & (df["task"] == task)]
    if len(rows) != 1:
        raise ValueError(f"Expected one row for {method}/{task}, found {len(rows)}")
    return float(rows.iloc[0][column]) * 100.0


def plot_main_results(main: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.6), sharey=True)
    x = np.arange(len(METHOD_ORDER))

    for index, (ax, task) in enumerate(zip(axes, "ABC")):
        means = [_value(main, method, task) for method in METHOD_ORDER]
        stds = [_value(main, method, task, "std_target_acc") for method in METHOD_ORDER]
        ax.bar(x, means, yerr=stds, color=COLORS, edgecolor="white", linewidth=0.5,
               capsize=2.5, error_kw={"elinewidth": 0.8})
        ax.set_title(TASK_TITLES[task], pad=9)
        ax.set_xticks(x, [METHOD_LABELS[m] for m in METHOD_ORDER], rotation=48, ha="right")
        ax.set_ylim(0, 105)
        ax.set_yticks(np.arange(0, 101, 20))
        ax.grid(axis="y", color="#D9D9D9", linewidth=0.6, alpha=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        if index == 0:
            ax.set_ylabel("Target accuracy (%)")

    fig.subplots_adjust(left=0.07, right=0.995, bottom=0.35, top=0.88, wspace=0.16)
    _save(fig, out_dir, "fig_main_record_grouped")


def _factorial_matrix(main: pd.DataFrame, factorial: pd.DataFrame, task: str) -> np.ndarray:
    return np.asarray([
        [
            _value(main, "source_kan", task),
            _value(main, "kan_dann", task),
            _value(factorial, "cdan_multilinear_kan", task),
        ],
        [
            _value(factorial, "source_mlp_matched", task),
            _value(main, "dann_mlp_matched", task),
            _value(factorial, "cdan_multilinear_mlp_matched", task),
        ],
    ])


def plot_factorial_heatmap(main: pd.DataFrame, factorial: pd.DataFrame, out_dir: Path) -> None:
    matrices = [_factorial_matrix(main, factorial, task) for task in "ABC"]
    fig = plt.figure(figsize=(10.8, 3.9))
    grid = fig.add_gridspec(
        1,
        4,
        width_ratios=[1.0, 1.0, 1.0, 0.055],
        left=0.12,
        right=0.96,
        bottom=0.27,
        top=0.84,
        wspace=0.34,
    )
    axes = [fig.add_subplot(grid[0, index]) for index in range(3)]
    colorbar_ax = fig.add_subplot(grid[0, 3])
    cmap = plt.get_cmap("viridis")

    for index, (ax, task, matrix) in enumerate(zip(axes, "ABC", matrices)):
        image = ax.imshow(matrix, cmap=cmap, vmin=0, vmax=100, aspect="auto")
        ax.set_title(TASK_TITLES[task], pad=11)
        ax.set_xticks(range(3), ["Source-only", "DANN", "CDAN\n(multilinear)"],
                      rotation=28, ha="right", rotation_mode="anchor")
        ax.set_yticks(range(2))
        if index == 0:
            ax.set_yticklabels(["KAN", "Matched MLP"])
        else:
            ax.set_yticklabels([])
            ax.tick_params(axis="y", length=0)

        for row in range(2):
            for col in range(3):
                value = matrix[row, col]
                color = "white" if value < 55 else "#111111"
                ax.text(col, row, f"{value:.2f}", ha="center", va="center",
                        fontsize=9, color=color)

        for spine in ax.spines.values():
            spine.set_linewidth(0.7)
            spine.set_color("#777777")

    # The fourth grid column keeps the shared colorbar outside all task panels.
    colorbar = fig.colorbar(image, cax=colorbar_ax)
    colorbar.set_label("Target accuracy (%)", labelpad=8)
    colorbar.set_ticks(np.arange(0, 101, 20))
    _save(fig, out_dir, "fig_factorial_heatmap")


def plot_interaction_effects(interaction: pd.DataFrame, out_dir: Path) -> None:
    order = [(task, alignment) for task in "ABC" for alignment in ("DANN", "CDAN-multilinear")]
    labels = [f"Task {task} / {alignment.replace('-multilinear', '')}" for task, alignment in order]
    means, lows, highs = [], [], []

    for task, alignment in order:
        rows = interaction[(interaction["task"] == task) & (interaction["alignment"] == alignment)]
        if len(rows) != 1:
            raise ValueError(f"Expected one interaction row for {task}/{alignment}")
        row = rows.iloc[0]
        means.append(float(row["mean_pp"]))
        lows.append(float(row["ci95_low_pp"]))
        highs.append(float(row["ci95_high_pp"]))

    y = np.arange(len(order))[::-1]
    means_array = np.asarray(means)
    errors = np.vstack([means_array - np.asarray(lows), np.asarray(highs) - means_array])
    colors = ["#0072B2" if alignment == "DANN" else "#D55E00" for _, alignment in order]

    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    ax.errorbar(means_array, y, xerr=errors, fmt="none", ecolor="#4D4D4D",
                elinewidth=1.2, capsize=3, zorder=1)
    ax.scatter(means_array, y, c=colors, s=40, edgecolor="white", linewidth=0.6, zorder=2)
    ax.axvline(0, color="#222222", linewidth=0.9, linestyle="--")
    ax.set_yticks(y, labels)
    ax.set_xlabel("Interaction effect (percentage points)")
    ax.grid(axis="x", color="#D9D9D9", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.subplots_adjust(left=0.27, right=0.97, bottom=0.16, top=0.96)
    _save(fig, out_dir, "fig_interaction_effects")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main-summary", type=Path)
    parser.add_argument("--factorial-summary", type=Path)
    parser.add_argument("--interaction", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "paper_figures")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    defaults = None
    if not (args.main_summary and args.factorial_summary and args.interaction):
        defaults = _default_paths()

    main_path = args.main_summary or defaults["main"]
    factorial_path = args.factorial_summary or defaults["factorial"]
    interaction_path = args.interaction or defaults["interaction"]

    _apply_style()
    main_df = pd.read_csv(main_path)
    factorial_df = pd.read_csv(factorial_path)
    interaction_df = pd.read_csv(interaction_path)

    plot_main_results(main_df, args.out)
    plot_factorial_heatmap(main_df, factorial_df, args.out)
    plot_interaction_effects(interaction_df, args.out)


if __name__ == "__main__":
    main()
