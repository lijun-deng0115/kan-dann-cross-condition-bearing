"""Journal-style figures: 600 dpi PNG + EPS vector, NPG palette."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.manifold import TSNE

import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config as C
from src.evaluate import collect_preds
from src.style import (
    C_LAMBDA,
    C_SOURCE,
    C_TARGET,
    CLASS_COLORS,
    CMAP_SEQ,
    FACE,
    GRID,
    INK,
    apply_rc,
    box_spines,
    despine,
    save_figure,
)
from src.utils import get_device

apply_rc(C.FIG_DPI)


def _save(fig, path: Path) -> list[Path]:
    return save_figure(fig, path, dpi=C.FIG_DPI, formats=C.FIG_FORMATS)


def plot_confusion(cm: np.ndarray, class_names, title: str, path: Path):
    cm = np.asarray(cm, dtype=np.float64)
    cm_n = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1e-8)
    n = cm_n.shape[0]
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    edges = np.arange(n + 1) - 0.5
    mesh = ax.pcolormesh(
        edges, edges, cm_n,
        cmap=CMAP_SEQ, vmin=0, vmax=1, shading="flat",
        edgecolors=FACE, linewidths=0.5,
    )
    ax.invert_yaxis()
    ax.set_aspect("equal")
    cb = fig.colorbar(mesh, ax=ax, fraction=0.046, pad=0.04)
    cb.outline.set_linewidth(0.6)
    cb.outline.set_edgecolor(INK)
    cb.ax.tick_params(length=2, width=0.6, colors=INK)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(class_names, fontsize=8)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title, pad=8)
    box_spines(ax)
    for i in range(n):
        for j in range(n):
            ax.text(
                j, i, f"{cm_n[i, j]:.2f}",
                ha="center", va="center",
                color=FACE if cm_n[i, j] >= 0.55 else INK,
                fontsize=7,
            )
    fig.tight_layout()
    _save(fig, path)


def plot_curves(csv_path: Path, title: str, out_path: Path):
    import pandas as pd

    df = pd.read_csv(csv_path)
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    if "loss" in df.columns:
        ax.plot(df["epoch"], df["loss"], label="Loss", color=NPG_SLATE, lw=1.4, zorder=2)
    ax.plot(
        df["epoch"], df["src_val_acc"],
        label="Source val.", color=C_SOURCE, lw=1.8, zorder=3,
    )
    if "alpha" in df.columns:
        ax2 = ax.twinx()
        ax2.plot(
            df["epoch"], df["alpha"],
            label=r"$\lambda$", color=C_LAMBDA, lw=1.3, ls="--", zorder=2,
        )
        ax2.set_ylabel(r"$\lambda$", color=C_LAMBDA)
        ax2.set_ylim(-0.05, 1.05)
        ax2.tick_params(axis="y", colors=C_LAMBDA, length=3, width=0.7)
        despine(ax2, right=True)
        ax2.spines["right"].set_color(C_LAMBDA)
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="lower right")
    else:
        ax.legend(loc="lower right")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_title(title, pad=8)
    ax.set_ylim(0, 1.02)
    ax.set_xlim(df["epoch"].min(), df["epoch"].max())
    ax.yaxis.grid(True, ls="--", lw=0.6, color=GRID)
    ax.set_axisbelow(True)
    despine(ax)
    fig.tight_layout()
    _save(fig, out_path)


def plot_tsne(model, src_loader, tgt_loader, device, title: str, path: Path, mcd: bool = False, max_n: int = 800):
    model.eval()
    y_s, _, f_s = collect_preds(model, src_loader, device, mcd=mcd)
    y_t, _, f_t = collect_preds(model, tgt_loader, device, mcd=mcd)

    def _sub(f, y, n):
        if len(f) <= n:
            return f, y
        rng = np.random.default_rng(0)
        idx = rng.choice(len(f), n, replace=False)
        return f[idx], y[idx]

    f_s, y_s = _sub(f_s, y_s, max_n // 2)
    f_t, y_t = _sub(f_t, y_t, max_n // 2)
    feat = np.concatenate([f_s, f_t], axis=0)
    domain = np.array([0] * len(f_s) + [1] * len(f_t))
    labels = np.concatenate([y_s, y_t])

    emb = TSNE(n_components=2, perplexity=30, init="pca", learning_rate="auto", random_state=0).fit_transform(feat)

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8))
    ax = axes[0]
    for d, name, marker, color in [
        (0, "Source", "o", C_SOURCE),
        (1, "Target", "^", C_TARGET),
    ]:
        m = domain == d
        ax.scatter(
            emb[m, 0], emb[m, 1],
            s=14, marker=marker, label=name, c=color,
            linewidths=0.15, edgecolors=FACE, zorder=3,
        )
    ax.set_title(f"{title}  (domain)", pad=8)
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.legend(loc="best", markerscale=1.3)
    despine(ax)

    ax = axes[1]
    ncls = int(labels.max()) + 1
    colors = CLASS_COLORS[:ncls]
    for c in range(ncls):
        m = labels == c
        ax.scatter(
            emb[m, 0], emb[m, 1],
            s=14, color=colors[c], label=C.CLASS_NAMES[c],
            linewidths=0.15, edgecolors=FACE, zorder=3,
        )
    ax.set_title(f"{title}  (class)", pad=8)
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.legend(fontsize=7, ncol=2, loc="best", markerscale=1.3)
    despine(ax)
    fig.tight_layout()
    _save(fig, path)


@torch.no_grad()
def dump_figures(method: str, task: str, seed: int):
    from src.dataset import build_dataloaders
    from src.evaluate import compute_metrics
    from src.models import build_model
    from src.protocol import RunConfig, protocol_figures, protocol_logs

    cfg = RunConfig(
        method=method,
        task=task,
        split_seed=seed,
        train_seed=seed,
        experiment_suite="main_multisplit",
        experiment_family="multi_split",
    )
    ckpt_path, json_path, csv_path = cfg.paths()
    if not ckpt_path.exists():
        raise FileNotFoundError(ckpt_path)

    device = get_device()
    loaders = build_dataloaders(task, seed=seed)
    model = build_model(method, loaders.n_classes, C.KAN_GRID, C.KAN_GRID_HEAD, C.KAN_SPLINE_ORDER).to(device)
    try:
        blob = torch.load(ckpt_path, map_location=device, weights_only=False)
    except TypeError:
        blob = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(blob["state_dict"] if "state_dict" in blob else blob)
    mcd = method == "mcd"

    y_true, y_pred, _ = collect_preds(model, loaders.target_test, device, mcd=mcd)
    metrics = compute_metrics(y_true, y_pred, loaders.n_classes)
    out = protocol_figures(cfg.protocol_version, cfg.experiment_suite)
    panel = f"{method.upper()}  |  Task {task}"
    plot_confusion(
        np.array(metrics["confusion"]),
        C.CLASS_NAMES,
        panel,
        out / "fig_confusion",
    )
    if csv_path.exists():
        plot_curves(csv_path, panel, out / "fig_curves")
    plot_tsne(
        model,
        loaders.source_val,
        loaders.target_test,
        device,
        panel,
        out / "fig_tsne",
        mcd=mcd,
    )
