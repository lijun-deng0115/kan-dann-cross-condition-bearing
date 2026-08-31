"""IEEE-style paper figures from globalnorm results."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config as C
from src.style import (
    BOX_CNN,
    BOX_DOM,
    BOX_GRL,
    BOX_HEAD,
    BOX_INPUT,
    BOX_KAN,
    C_ACC,
    C_F1,
    FACE,
    GRID,
    INK,
    METHOD_COLORS,
    NPG_NAVY,
    NPG_RED,
    NPG_SLATE,
    apply_rc,
    despine,
    save_figure,
)

METHOD_ORDER = ["source_kan", "kan_no_grl", "kan_dann"]
COMPARISON_ORDER = list(C.EXTRA_METHODS)
TABLE_I_ORDER = list(C.EXTRA_METHODS)
METHOD_LABELS = dict(C.METHOD_LABELS)
METHOD_LABELS.setdefault("cdan", "CDAN (concat)")
TASK_TITLES = {
    "A": "Task A  (speed)",
    "B": "Task B  (torque)",
    "C": "Task C  (radial force)",
}


def _read_rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        data = data.get("rows", data.get("results", []))
    return list(data)


def _ensure_mean_std(rows: list[dict]) -> list[dict]:
    if not rows:
        return rows
    if "mean_target_acc" in rows[0]:
        return rows
    from src.extra_experiments import aggregate_runs

    keys = [(r.get("method"), r.get("task")) for r in rows]
    if len(keys) != len(set(keys)):
        return aggregate_runs(rows)
    out = []
    for r in rows:
        item = dict(r)
        item.setdefault("mean_target_acc", float(r["target_acc"]))
        item.setdefault("std_target_acc", 0.0)
        item.setdefault("mean_target_f1", float(r["target_f1"]))
        item.setdefault("std_target_f1", 0.0)
        item.setdefault("mean_target_precision", float(r["target_precision"]))
        item.setdefault("std_target_precision", 0.0)
        item.setdefault("mean_target_recall", float(r["target_recall"]))
        item.setdefault("std_target_recall", 0.0)
        item.setdefault("n_seeds", 1)
        item.setdefault("seeds", [int(r.get("seed", C.SEED))])
        out.append(item)
    return out


def _load_df(json_path: Path | None = None, experiment_suite: str = "main_multisplit") -> pd.DataFrame:
    from src.protocol import PROTOCOL_VERSION, protocol_logs

    if json_path is None:
        path = protocol_logs(PROTOCOL_VERSION, experiment_suite) / f"summary_{experiment_suite}.json"
    else:
        path = Path(json_path)
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}")
    rows = _read_rows(path)
    if not rows:
        raise ValueError(f"Empty summary: {path}")
    invalid = [
        r for r in rows
        if r.get("experiment_suite") != experiment_suite
        or r.get("protocol_version") != PROTOCOL_VERSION
    ]
    if invalid:
        raise ValueError(f"Summary contains missing/mismatched suite or protocol metadata: {path}")
    rows = _ensure_mean_std(rows)
    df = pd.DataFrame(rows)
    df["target_acc"] = df["mean_target_acc"]
    df["target_f1"] = df["mean_target_f1"]
    df["target_precision"] = df["mean_target_precision"]
    df["target_recall"] = df["mean_target_recall"]
    return df


def _pick(df: pd.DataFrame, method: str, task: str) -> pd.Series:
    hit = df[(df["method"] == method) & (df["task"] == task)]
    if hit.empty:
        raise KeyError(f"no row for {method} / Task {task}")
    return hit.iloc[0]


def _has(df: pd.DataFrame, method: str) -> bool:
    return bool((df["method"] == method).any())


def _is_multi(df: pd.DataFrame) -> bool:
    if "n_seeds" in df.columns:
        return int(df["n_seeds"].fillna(1).max()) > 1
    if "std_target_acc" in df.columns:
        return float(df["std_target_acc"].fillna(0).abs().max()) > 0
    return False


def _fmt_pm(mean: float, std: float, multi: bool) -> str:
    m = float(mean) * 100
    if not multi:
        return f"{m:.2f}"
    return f"{m:.2f} ± {float(std) * 100:.2f}"


def draw_architecture(out: Path) -> None:
    """KAN-DANN architecture at IEEE/A4 double-column width (7.16 in)."""
    apply_rc(C.FIG_DPI)
    plt.rcParams["svg.fonttype"] = "path"

    W, H = 7.65, 3.55
    fig, ax = plt.subplots(figsize=(W, H))
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.03, top=0.97)
    ax.set_xlim(0.0, W)
    ax.set_ylim(0.0, H)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.patch.set_facecolor(FACE)
    ax.set_facecolor(FACE)

    fs, fs_eq, lw = 9.0, 10.5, 0.85
    # Independent positions: changing one annotation never moves another.
    FAULT_TITLE_POS = (3.78, 3.14)
    DOMAIN_TITLE_POS = (3.78, 1.44)
    CLS_LABEL_POS = (6.34, 2.92)
    DOM_LABEL_POS = (6.34, 0.24)
    y_mid = 1.62
    y_top, y_bot = 2.48, 0.78
    h_head = 0.92
    y_top_box, y_bot_box = 2.02, 0.32
    heads_x = 3.82

    def group(x, y, w, h, fc):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.0,rounding_size=0.07",
            facecolor=fc, edgecolor="#D7DCE3", linewidth=0.6, zorder=0,
        ))

    def box(x, y, w, h, fc, ec=INK, elw=lw, z=2, rad=0.06):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad=0.0,rounding_size={rad}",
            facecolor=fc, edgecolor=ec, linewidth=elw, zorder=z, clip_on=False,
        ))

    def chip(x, y, w, h, fc):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.0,rounding_size=0.04",
            facecolor=fc, edgecolor="#C8D0DA", linewidth=0.4, zorder=2, clip_on=False,
        ))

    def label(x, y, text, size=fs, color=INK):
        ax.text(x, y, text, ha="center", va="center", fontsize=size, color=color,
                linespacing=1.28, zorder=3)

    def arrow(x1, y1, x2, y2, color=INK, width=0.95, scale=7.5):
        ax.add_patch(FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>", mutation_scale=scale,
            linewidth=width, color=color, shrinkA=0, shrinkB=0, zorder=4,
        ))

    def hline(x1, x2, y, color=INK, width=0.95):
        ax.plot([x1, x2], [y, y], color=color, lw=width, solid_capstyle="butt", zorder=1)

    def vline(x, y1, y2, color=INK, width=0.95):
        ax.plot([x, x], [y1, y2], color=color, lw=width, solid_capstyle="butt", zorder=1)

    group(0.06, 0.18, 2.72, 2.92, "#F3F6F9")
    group(3.70, 1.90, 2.56, 1.18, "#FBF1EF")
    group(3.70, 0.18, 2.56, 1.18, "#F6F3EC")

    ax.text(0.12, 2.96, "Shared backbone", fontsize=fs, color=NPG_NAVY, ha="left", va="center")
    # Place group titles just above their enclosing frames.
    ax.text(*FAULT_TITLE_POS, "Fault classification", fontsize=fs, color=NPG_RED, ha="left", va="bottom")
    ax.text(*DOMAIN_TITLE_POS, "Domain alignment", fontsize=fs, color=NPG_SLATE, ha="left", va="bottom")

    box(0.12, 1.22, 0.78, 0.80, BOX_INPUT)
    label(0.51, y_mid, "Input\n$1\\times 2048$\nvibration")

    cnn_x, cnn_w, cnn_y, cnn_h = 1.02, 1.64, 0.32, 2.58
    box(cnn_x, cnn_y, cnn_w, cnn_h, BOX_CNN)
    cx = cnn_x + cnn_w / 2
    label(cx, 2.76, "Feature extractor")
    label(cx, 2.56, "1D-CNN · BN–ReLU–Pool", color="#5A6578")
    inset = 0.14
    chip_x = cnn_x + inset
    chip_w = cnn_w - 2 * inset
    for cy, txt in ((2.14, r"Conv  $1\!\to\!32$"),
                    (1.72, r"Conv  $32\!\to\!64$"),
                    (1.30, r"Conv  $64\!\to\!128$")):
        chip(chip_x, cy, chip_w, 0.34, "#F7FAFC")
        label(cx, cy + 0.17, txt)
    chip(chip_x, 0.44, chip_w, 0.72, "#EEF3F8")
    label(cx, 0.80, "GAP\n$\\rightarrow$ 128-d")

    feat_x, feat_w = 2.86, 0.70
    box(feat_x, 1.30, feat_w, 0.64, "#FFFFFF", elw=1.0)
    label(feat_x + feat_w / 2, y_mid, "feature\n128-d")

    kan_w = 1.18
    box(heads_x, y_top_box, kan_w, h_head, BOX_KAN, ec=NPG_RED, elw=1.1)
    label(heads_x + kan_w / 2, y_top, "KAN classifier\n$128\\!\\to\\!64\\!\\to\\!9$\nB-spline, grid 5 / 3")
    sm_x, sm_w = 5.14, 0.76
    box(sm_x, y_top_box, sm_w, h_head, BOX_HEAD)
    label(sm_x + sm_w / 2, y_top, "Softmax\n9 classes")

    grl_w = 0.50
    box(heads_x, y_bot_box, grl_w, h_head, BOX_GRL)
    label(heads_x + grl_w / 2, y_bot, "GRL\n$\\alpha$")
    disc_x, disc_w = 4.44, 0.94
    box(disc_x, y_bot_box, disc_w, h_head, BOX_GRL)
    label(disc_x + disc_w / 2, y_bot, "Discriminator\n$128\\!\\to\\!64\\!\\to\\!1$")
    dom_x, dom_w = 5.50, 0.64
    box(dom_x, y_bot_box, dom_w, h_head, BOX_DOM)
    label(dom_x + dom_w / 2, y_bot, "Domain\n0 / 1")

    heads_r = max(sm_x + sm_w, dom_x + dom_w)
    loss_x, loss_w = 6.92, 0.60
    box(loss_x, 1.20, loss_w, 0.84, "#EEF2F7", ec=NPG_NAVY, elw=1.0)
    label(loss_x + loss_w / 2, y_mid, "$L=L_{\\mathrm{cls}}$\n$+\\;L_{\\mathrm{dom}}$", fs_eq)

    arrow(0.90, y_mid, cnn_x, y_mid)
    arrow(cnn_x + cnn_w, y_mid, feat_x, y_mid)

    jx = 3.66
    hline(feat_x + feat_w, jx, y_mid)
    vline(jx, y_bot, y_top)
    hline(jx, heads_x - 0.08, y_top)
    hline(jx, heads_x - 0.08, y_bot)
    arrow(heads_x - 0.08, y_top, heads_x, y_top)
    arrow(heads_x - 0.08, y_bot, heads_x, y_bot)
    arrow(heads_x + kan_w, y_top, sm_x, y_top)
    arrow(heads_x + grl_w, y_bot, disc_x, y_bot)
    arrow(disc_x + disc_w, y_bot, dom_x, y_bot)

    mx = 6.82
    hline(heads_r + 0.08, mx, y_top, color=NPG_NAVY)
    hline(heads_r + 0.08, mx, y_bot, color=NPG_NAVY)
    vline(mx, y_bot, y_top, color=NPG_NAVY)
    arrow(mx, y_mid, loss_x, y_mid, color=NPG_NAVY)
    # Independent absolute positions keep the two loss labels decoupled.
    ax.text(*CLS_LABEL_POS, r"$L_{\mathrm{cls}}$", fontsize=fs, color=NPG_NAVY,
            ha="right", va="bottom",
            bbox=dict(boxstyle="square,pad=0.12", fc=FACE, ec="none"))
    ax.text(*DOM_LABEL_POS, r"$L_{\mathrm{dom}}$", fontsize=fs, color=NPG_NAVY,
            ha="right", va="top",
            bbox=dict(boxstyle="square,pad=0.12", fc=FACE, ec="none"))

    ax.text(0.10, 3.38, "Proposed KAN-DANN", fontsize=11.0, color=NPG_NAVY,
            ha="left", va="center")
    ax.text(2.72, 3.38, "cross-condition bearing fault diagnosis",
            fontsize=fs, color=NPG_SLATE, ha="left", va="center")

    save_figure(fig, out, dpi=C.FIG_DPI, formats=("png", "svg", "eps"))


def draw_ablation_bars(df: pd.DataFrame, out: Path) -> None:
    """Single-column KAN ablation: three variants grouped by transfer task."""
    apply_rc(C.FIG_DPI)
    fig, ax = plt.subplots(figsize=(3.50, 2.85))
    multi = _is_multi(df)
    x = np.arange(3)
    width = 0.23
    labels = {
        "source_kan": "Source-only KAN",
        "kan_no_grl": "Domain loss, no GRL",
        "kan_dann": "KAN-DANN",
    }
    for index, method in enumerate(METHOD_ORDER):
        means = [float(_pick(df, method, task)["target_acc"]) * 100 for task in "ABC"]
        errors = [float(_pick(df, method, task).get("std_target_acc", 0.0)) * 100 for task in "ABC"]
        ax.bar(
            x + (index - 1) * width, means, width,
            yerr=errors if multi else None,
            label=labels[method], color=METHOD_COLORS[method],
            edgecolor=INK, linewidth=0.45, capsize=2.2, zorder=3,
            error_kw=dict(ecolor=INK, lw=0.65, capthick=0.65),
        )
    ax.set_xticks(x)
    ax.set_xticklabels(["Task A\nSpeed", "Task B\nTorque", "Task C\nRadial force"], fontsize=8)
    ax.set_ylabel("Target accuracy (%)")
    ax.set_ylim(0, 105)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.yaxis.grid(True, ls="--", lw=0.55, color=GRID)
    ax.set_axisbelow(True)
    despine(ax)
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=1,
        fontsize=7.2, handlelength=1.6, borderaxespad=0.2,
    )
    fig.subplots_adjust(left=0.18, right=0.98, bottom=0.18, top=0.74)
    save_figure(fig, out, dpi=C.FIG_DPI, formats=C.FIG_FORMATS)


def draw_comparison_line(df: pd.DataFrame, out: Path) -> None:
    apply_rc(C.FIG_DPI)
    fig, ax = plt.subplots(figsize=(5.8, 3.8))
    x = np.arange(3)
    markers = {
        "source_kan": "o", "dann_fc": "s", "dann_fc_ln": "D",
        "dann_mlp_matched": "X", "cdan_concat": "v", "cdan_multilinear": "P",
        "deep_coral": "h", "kan_no_grl": "^", "kan_dann": "*", "cdan": "v",
    }
    lws = {m: 1.35 for m in COMPARISON_ORDER}
    lws.update({"dann_fc_ln": 2.2, "kan_dann": 2.2})
    multi = _is_multi(df)
    methods = [m for m in COMPARISON_ORDER if _has(df, m)]

    for m in methods:
        accs = np.array([float(_pick(df, m, t)["target_acc"]) * 100 for t in "ABC"])
        stds = np.array([float(_pick(df, m, t).get("std_target_acc", 0.0)) * 100 for t in "ABC"])
        ax.errorbar(
            x, accs, yerr=stds if multi else None,
            marker=markers.get(m, "o"), color=METHOD_COLORS[m],
            label=METHOD_LABELS[m], lw=lws[m], markersize=7.5,
            markerfacecolor=METHOD_COLORS[m], markeredgecolor=FACE, markeredgewidth=0.6,
            capsize=2.5 if multi else 0, elinewidth=0.7,
            zorder=5 if m in {"dann_fc_ln", "kan_dann"} else 3,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([TASK_TITLES[t] for t in "ABC"])
    ax.set_ylabel("Target accuracy (%)")
    ax.set_ylim(0, 105)
    ax.yaxis.grid(True, ls="--", lw=0.6, color=GRID)
    ax.set_axisbelow(True)
    despine(ax)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=7.2)
    fig.tight_layout()
    save_figure(fig, out, dpi=C.FIG_DPI, formats=C.FIG_FORMATS)


def _seed_values(row: pd.Series, field: str) -> list[float]:
    values = []
    for record in row.get("per_seed", []) or []:
        if field in record:
            values.append(float(record[field]) * 100.0)
    return values


def draw_main_metrics(df: pd.DataFrame, out: Path) -> None:
    """Single-column vertical three-panel accuracy figure for IEEE layouts."""
    apply_rc(C.FIG_DPI)
    methods = [m for m in COMPARISON_ORDER if _has(df, m)]
    labels = [METHOD_LABELS[m] for m in methods]
    fig, axes = plt.subplots(3, 1, figsize=(3.50, 7.35), sharex=True)
    x = np.arange(len(methods))
    for ax, task, panel in zip(axes, "ABC", ["(a)", "(b)", "(c)"]):
        means = [float(_pick(df, m, task)["target_acc"]) * 100 for m in methods]
        errors = [float(_pick(df, m, task).get("std_target_acc", 0.0)) * 100 for m in methods]
        bars = ax.bar(
            x, means, 0.70, yerr=errors,
            color=[METHOD_COLORS[m] for m in methods], edgecolor="#333333",
            linewidth=0.45, capsize=2.0, zorder=3,
            error_kw=dict(ecolor="#333333", lw=0.65, capthick=0.65),
        )
        ax.set_title(f"Task {task}", loc="left", pad=3, fontweight="bold")
        ax.set_ylim(0, 105)
        ax.yaxis.grid(True, color=GRID, linewidth=0.55, linestyle="--")
        ax.set_axisbelow(True)
        ax.text(0.98, 0.94, panel, transform=ax.transAxes, ha="right", va="top", fontweight="bold")
        despine(ax)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([])
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, rotation=62, ha="right", fontsize=7)
    axes[0].set_ylabel("Accuracy (%)")
    axes[1].set_ylabel("Accuracy (%)")
    axes[2].set_ylabel("Accuracy (%)")
    fig.tight_layout()
    save_figure(fig, out, dpi=C.FIG_DPI, formats=C.FIG_FORMATS)


def draw_seed_stability(df: pd.DataFrame, out: Path) -> None:
    """Double-column three-row horizontal boxplots with all seed observations."""
    apply_rc(C.FIG_DPI)
    methods = [m for m in COMPARISON_ORDER if _has(df, m)]
    compact_labels = {
        "dann_fc": "DANN-FC",
        "dann_fc_ln": "DANN-FC-LN",
        "dann_mlp_matched": "DANN-Matched-MLP",
        "source_kan": "Source-only KAN",
        "kan_no_grl": "Domain loss, no GRL",
        "kan_dann": "KAN-DANN",
        "cdan_concat": "CDAN-Concat",
        "cdan_multilinear": "CDAN-Multilinear",
        "deep_coral": "Deep CORAL",
    }
    fig, axes = plt.subplots(3, 1, figsize=(7.16, 6.0), sharex=False)
    rng = np.random.default_rng(2026)
    positions = np.arange(1, len(methods) + 1)
    for panel, (ax, task) in enumerate(zip(axes, "ABC")):
        values = [_seed_values(_pick(df, m, task), "target_acc") for m in methods]
        if any(not v for v in values):
            raise ValueError("Seed-level target accuracy is required for stability plots")
        bp = ax.boxplot(
            values, vert=False, positions=positions, patch_artist=True,
            widths=0.52, showfliers=False,
        )
        for patch, method in zip(bp["boxes"], methods):
            patch.set_facecolor(METHOD_COLORS[method])
            patch.set_edgecolor(INK)
            patch.set_linewidth(0.65)
        for element in ("whiskers", "caps", "medians"):
            for item in bp[element]:
                item.set_color(INK)
                item.set_linewidth(0.7)
        for position, vals in zip(positions, values):
            jitter = rng.uniform(-0.10, 0.10, len(vals))
            ax.scatter(vals, position + jitter, s=9, facecolor=FACE, edgecolor=INK,
                       linewidth=0.45, alpha=0.9, zorder=4)
        ax.set_yticks(positions)
        ax.set_yticklabels([compact_labels[m] for m in methods], fontsize=7.3)
        ax.invert_yaxis()
        ax.set_xlim({"A": (20, 52), "B": (98.5, 100.2), "C": (70, 100)}[task])
        ax.xaxis.grid(True, color=GRID, linewidth=0.5, linestyle="--")
        ax.set_axisbelow(True)
        ax.text(0.01, 0.96, f"({chr(97 + panel)}) Task {task}", transform=ax.transAxes,
                ha="left", va="top", fontsize=9, fontweight="bold")
        despine(ax)
    axes[-1].set_xlabel("Target accuracy (%)")
    fig.subplots_adjust(left=0.24, right=0.98, bottom=0.09, top=0.98, hspace=0.22)
    save_figure(fig, out, dpi=C.FIG_DPI, formats=C.FIG_FORMATS)


def draw_accuracy_parameters(df: pd.DataFrame, out: Path) -> None:
    """Average cross-task accuracy versus trainable parameter count."""
    apply_rc(C.FIG_DPI)
    methods = [m for m in COMPARISON_ORDER if _has(df, m)]
    # Keep the near-identical 126k-parameter controls legible. Their cross-task
    # means differ by only about 0.03 points, so a shared offset overlaps labels.
    label_offsets = {
        "dann_mlp_matched": (7, 10),
        "kan_dann": (7, -15),
    }
    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    for method in methods:
        rows = [_pick(df, method, task) for task in "ABC"]
        params = [int((row.get("per_seed") or [{}])[0].get("parameter_count", 0)) for row in rows]
        if not params[0]:
            continue
        mean_acc = np.mean([float(row["target_acc"]) for row in rows]) * 100
        marker = "D" if method == "dann_fc_ln" else ("*" if method == "kan_dann" else "o")
        size = 105 if method in {"dann_fc_ln", "kan_dann"} else 55
        ax.scatter(params[0] / 1000, mean_acc, s=size, marker=marker,
                   color=METHOD_COLORS[method], edgecolor=INK, linewidth=0.55, zorder=4)
        offset = label_offsets.get(method, (4, 4))
        arrowprops = None
        if method in label_offsets:
            arrowprops = {
                "arrowstyle": "-",
                "color": METHOD_COLORS[method],
                "linewidth": 0.6,
                "shrinkA": 1.5,
                "shrinkB": 4.0,
            }
        ax.annotate(
            METHOD_LABELS[method],
            (params[0] / 1000, mean_acc),
            xytext=offset,
            textcoords="offset points",
            fontsize=7,
            va="bottom" if offset[1] >= 0 else "top",
            arrowprops=arrowprops,
        )
    ax.set_xlabel("Trainable parameters (thousands)")
    ax.set_ylabel("Mean target accuracy across tasks (%)")
    ax.grid(True, color=GRID, linewidth=0.5, linestyle="--")
    ax.set_axisbelow(True)
    despine(ax)
    fig.tight_layout()
    save_figure(fig, out, dpi=C.FIG_DPI, formats=C.FIG_FORMATS)


def write_table_csv(df: pd.DataFrame, out_dir: Path) -> None:
    """Export paper tables as CSV (not images). Mean ± std when multi-seed."""
    desc = {
        "source_kan": "KAN, no domain adaptation",
        "dann_fc": "DANN with FC classifier",
        "dann_fc_ln": "DANN with LayerNorm-enhanced FC classifier",
        "dann_mlp_matched": "DANN with parameter-matched MLP classifier",
        "cdan_concat": "CDAN (concat)",
        "cdan_multilinear": "CDAN (multilinear)",
        "deep_coral": "Deep CORAL covariance alignment",
        "kan_no_grl": "KAN + domain loss, no GRL",
        "kan_dann": "Full KAN-DANN",
    }
    multi = _is_multi(df)

    table_i = [m for m in TABLE_I_ORDER if _has(df, m)]
    cross = []
    for m in table_i:
        row = {"Method": METHOD_LABELS[m]}
        accs = []
        for t in "ABC":
            d = _pick(df, m, t)
            row[f"Task{t}_Acc"] = _fmt_pm(d["target_acc"], d.get("std_target_acc", 0.0), multi)
            row[f"Task{t}_Precision"] = _fmt_pm(d["target_precision"], d.get("std_target_precision", 0.0), multi)
            row[f"Task{t}_Recall"] = _fmt_pm(d["target_recall"], d.get("std_target_recall", 0.0), multi)
            row[f"Task{t}_F1"] = _fmt_pm(d["target_f1"], d.get("std_target_f1", 0.0), multi)
            accs.append(float(d["target_acc"]) * 100)
        row["Mean_Acc"] = f"{float(np.mean(accs)):.2f}"
        cross.append(row)
    p1 = out_dir / "table_cross_task.csv"
    pd.DataFrame(cross).to_csv(p1, index=False, encoding="utf-8-sig")
    print(f"saved {p1}")

    abla = []
    for m in METHOD_ORDER:
        if not _has(df, m):
            continue
        row = {"Variant": METHOD_LABELS[m], "Setting": desc[m]}
        for t in "ABC":
            d = _pick(df, m, t)
            row[f"Task{t}_Acc"] = _fmt_pm(d["target_acc"], d.get("std_target_acc", 0.0), multi)
            row[f"Task{t}_F1"] = _fmt_pm(d["target_f1"], d.get("std_target_f1", 0.0), multi)
        abla.append(row)
    p2 = out_dir / "table_ablation.csv"
    pd.DataFrame(abla).to_csv(p2, index=False, encoding="utf-8-sig")
    print(f"saved {p2}")

    long_rows = []
    methods = [m for m in COMPARISON_ORDER if _has(df, m)]
    for m in methods:
        for t in "ABC":
            d = _pick(df, m, t)
            raw_seeds = d.get("train_seeds", d.get("seeds", [C.SEED]))
            if isinstance(raw_seeds, str):
                seeds = [int(s) for s in raw_seeds.split(",") if s.strip()]
            else:
                seeds = [int(s) for s in list(raw_seeds)]
            best_epoch = d.get("best_epoch", d.get("mean_best_epoch", ""))
            long_rows.append({
                "method_id": m,
                "method": METHOD_LABELS[m],
                "task": t,
                "n_seeds": int(d.get("n_seeds", len(seeds))),
                "seeds": ",".join(str(int(s)) for s in seeds),
                "best_epoch": "" if best_epoch in (None, "") else int(best_epoch),
                "target_acc_mean": round(float(d["target_acc"]) * 100, 4),
                "target_acc_std": round(float(d.get("std_target_acc", 0.0)) * 100, 4),
                "target_precision_mean": round(float(d["target_precision"]) * 100, 4),
                "target_recall_mean": round(float(d["target_recall"]) * 100, 4),
                "target_f1_mean": round(float(d["target_f1"]) * 100, 4),
                "target_f1_std": round(float(d.get("std_target_f1", 0.0)) * 100, 4),
                "source_val_acc_mean": round(float(d.get("source_val_acc", d.get("mean_source_val_acc", 0.0))) * 100, 4),
            })
    p3 = out_dir / "table_metrics.csv"
    pd.DataFrame(long_rows).to_csv(p3, index=False, encoding="utf-8-sig")
    print(f"saved {p3}")


def write_complexity_csv(out_dir: Path, json_path: Path | None = None) -> None:
    from src.protocol import PROTOCOL_VERSION, protocol_logs
    path = Path(json_path or protocol_logs(PROTOCOL_VERSION, "main_multisplit") / "complexity.json")
    if not path.exists():
        print(f"skip Table III (missing {path.name})")
        return
    rows = _read_rows(path)
    labels = {
        "source_kan": "Source-only KAN",
        "dann_fc": "DANN (FC)",
        "cdan": "CDAN (FC)",
        "kan_dann": "KAN-DANN (ours)",
    }
    table = []
    for r in rows:
        gpu = r.get("inference_ms_gpu")
        table.append({
            "Method": labels.get(r["method"], r["method"]),
            "Total_Params": int(r["total_params"]),
            "FLOPs": int(r["flops"]),
            "Inference_CPU_ms": r.get("inference_ms_cpu"),
            "Inference_GPU_ms": gpu if gpu is not None else "",
        })
    p = out_dir / "table_complexity.csv"
    pd.DataFrame(table).to_csv(p, index=False, encoding="utf-8-sig")
    print(f"saved {p}")


def draw_noise_robustness(out: Path, json_path: Path | None = None) -> None:
    from src.protocol import PROTOCOL_VERSION, protocol_logs
    path = Path(json_path or protocol_logs(PROTOCOL_VERSION, "main_multisplit") / "noise_robustness.json")
    if not path.exists():
        print(f"skip fig_noise_robustness (missing {path.name})")
        return
    from src.extra_experiments import noise_json_is_broken

    if noise_json_is_broken(path):
        print(
            f"skip fig_noise_robustness: {path.name} looks broken "
            f"(clean < 80% or never recovers to 80%). Re-run: python -u main.py --noise",
        )
        return
    with open(path, encoding="utf-8") as f:
        payload = json.load(f)
    snr = np.array(payload["snr_levels"], dtype=float)
    apply_rc(C.FIG_DPI)
    fig, ax = plt.subplots(figsize=(5.8, 3.8))
    markers = {"kan_dann": "o", "dann_fc": "s"}
    for method, rec in payload["methods"].items():
        if not rec.get("mean"):
            continue
        mean = np.array(rec["mean"], dtype=float) * 100
        std = np.array(rec.get("std") or [0.0] * len(mean), dtype=float) * 100
        ax.errorbar(
            snr, mean, yerr=std,
            marker=markers.get(method, "o"), color=METHOD_COLORS.get(method, INK),
            label=METHOD_LABELS.get(method, method), lw=1.8, markersize=7.5,
            markerfacecolor=METHOD_COLORS.get(method, INK), markeredgecolor=FACE,
            markeredgewidth=0.6, capsize=3, elinewidth=0.8, zorder=3,
        )
    cleans = [
        float(rec["mean_clean"]) * 100
        for rec in payload["methods"].values()
        if rec.get("mean_clean") is not None
    ]
    if cleans:
        ax.axhline(
            float(np.mean(cleans)), color=INK, ls="--", lw=1.0, alpha=0.55,
            label="CLEAN", zorder=2,
        )
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("Target accuracy (%)")
    ax.set_xticks(snr)
    vals = []
    for rec in payload["methods"].values():
        if rec.get("mean"):
            vals.extend(np.array(rec["mean"], dtype=float) * 100)
        if rec.get("mean_clean") is not None:
            vals.append(float(rec["mean_clean"]) * 100)
    ymin = 40.0
    if vals:
        ymin = min(40.0, max(0.0, float(min(vals)) - 5.0))
    ax.set_ylim(ymin, 102.0)
    ax.yaxis.grid(True, ls="--", lw=0.6, color=GRID)
    ax.set_axisbelow(True)
    despine(ax)
    ax.legend(loc="lower right")
    fig.tight_layout()
    save_figure(fig, out, dpi=C.FIG_DPI, formats=C.FIG_FORMATS)


def _rename_experiment_figs(out_dir: Path) -> None:
    """Place t-SNE / confusion / curves in figures/ with fig_ prefix."""
    mapping = {
        "tsne.png": "fig_tsne.png",
        "tsne.eps": "fig_tsne.eps",
        "confusion.png": "fig_confusion.png",
        "confusion.eps": "fig_confusion.eps",
        "curves.png": "fig_curves.png",
        "curves.eps": "fig_curves.eps",
    }
    for src_name, dst_name in mapping.items():
        src = out_dir / src_name
        dst = out_dir / dst_name
        if src.exists() and src.resolve() != dst.resolve():
            shutil.copy2(src, dst)
            print(f"copied {src.name} -> {dst.name}")


def generate_all(
    json_path: Path | None = None,
    out_dir: Path | None = None,
    experiment_suite: str = "main_multisplit",
) -> Path:
    apply_rc(C.FIG_DPI)
    from src.protocol import PROTOCOL_VERSION, protocol_figures
    out_dir = Path(out_dir or protocol_figures(PROTOCOL_VERSION, experiment_suite))
    out_dir.mkdir(parents=True, exist_ok=True)
    df = _load_df(json_path, experiment_suite=experiment_suite)

    draw_architecture(out_dir / "fig_architecture")
    draw_main_metrics(df, out_dir / "fig_main_metrics")
    draw_seed_stability(df, out_dir / "fig_seed_stability")
    draw_accuracy_parameters(df, out_dir / "fig_accuracy_parameters")
    draw_ablation_bars(df, out_dir / "fig_ablation_bar")
    draw_comparison_line(df, out_dir / "fig_comparison_line")
    write_table_csv(df, out_dir)
    write_complexity_csv(out_dir)
    draw_noise_robustness(out_dir / "fig_noise_robustness")
    _rename_experiment_figs(out_dir)

    print("\nTarget accuracy (%)")
    methods = [m for m in COMPARISON_ORDER if _has(df, m)]
    multi = _is_multi(df)
    for m in methods:
        accs = [_pick(df, m, t)["target_acc"] * 100 for t in "ABC"]
        stds = [_pick(df, m, t).get("std_target_acc", 0.0) * 100 for t in "ABC"]
        if multi:
            print(
                f"  {METHOD_LABELS[m]:22s}  "
                f"A={accs[0]:5.2f}±{stds[0]:.2f}  "
                f"B={accs[1]:5.2f}±{stds[1]:.2f}  "
                f"C={accs[2]:5.2f}±{stds[2]:.2f}  mean={np.mean(accs):5.2f}"
            )
        else:
            print(
                f"  {METHOD_LABELS[m]:22s}  A={accs[0]:5.2f}  B={accs[1]:5.2f}  "
                f"C={accs[2]:5.2f}  mean={np.mean(accs):5.2f}"
            )
    print(f"\nPaper figures -> {out_dir}")
    return out_dir
