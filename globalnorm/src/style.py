"""IEEE-oriented, color-blind-safe paper figure style."""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# NPG discrete colors (ggsci::pal_npg)
NPG_RED = "#E64B35"
NPG_CYAN = "#4DBBD5"
NPG_TEAL = "#00A087"
NPG_NAVY = "#3C5488"
NPG_SALMON = "#F39B7F"
NPG_SLATE = "#8491B4"
NPG_MINT = "#91D1C2"
NPG_CRIMSON = "#DC0000"
NPG_BROWN = "#7E6148"
NPG_TAN = "#B09C85"

INK = "#2F2F2F"
GRID = "#E5E5E5"
FACE = "#FFFFFF"

# Semantic roles
C_SOURCE = NPG_NAVY
C_TARGET = NPG_RED
C_LAMBDA = NPG_SLATE
C_ACC = NPG_NAVY
C_F1 = NPG_RED

METHOD_COLORS = {
    "source_kan": "#7F7F7F",
    "dann_fc": "#56B4E9",
    "dann_fc_ln": "#0072B2",
    "dann_mlp_matched": "#009E73",
    "kan_no_grl": "#CC79A7",
    "kan_dann": "#D55E00",
    "cdan": "#E69F00",
    "cdan_concat": "#E69F00",
    "cdan_multilinear": "#F0C05A",
    "deep_coral": "#6B8E23",
}

BOX_INPUT = "#EEF2F6"
BOX_CNN = "#D6DEE8"
BOX_KAN = "#F8D7D3"
BOX_HEAD = "#D4EDE8"
BOX_GRL = "#E8E4DC"
BOX_DOM = "#E5E9EF"

# 9 classes: healthy=navy, IR-A=cool, OR-A=warm, real=earth
CLASS_COLORS = [
    NPG_NAVY,     # K001 healthy
    NPG_CYAN,     # KI01 IR-A
    NPG_TEAL,     # KI03 IR-A
    NPG_MINT,     # KI07 IR-A
    NPG_RED,      # KA01 OR-A
    NPG_SALMON,   # KA03 OR-A
    NPG_CRIMSON,  # KA07 OR-A
    NPG_BROWN,    # KI04 IR-R
    NPG_TAN,      # KA04 OR-R
]

CMAP_SEQ = LinearSegmentedColormap.from_list(
    "npg_navy",
    ["#F7F9FC", "#D6DEE8", "#8A9BB3", NPG_NAVY, "#1F2D4A"],
)

RC = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "axes.labelcolor": INK,
    "axes.edgecolor": INK,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "legend.frameon": False,
    "legend.handlelength": 1.6,
    "text.color": INK,
    "figure.facecolor": FACE,
    "axes.facecolor": FACE,
    "axes.unicode_minus": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "ps.useafm": False,
    "pdf.use14corefonts": False,
}


def apply_rc(dpi: int = 600) -> None:
    plt.rcParams.update(RC)
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["savefig.dpi"] = dpi
    plt.rcParams["savefig.facecolor"] = FACE


def save_figure(fig, path, dpi: int = 600, formats: tuple[str, ...] = ("png", "pdf", "eps")) -> list:
    """Write high-resolution raster and vector versions with one style."""
    from pathlib import Path

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stem = path.with_suffix("")
    saved = []
    for ext in formats:
        out = stem.with_suffix(f".{ext}")
        fig.savefig(
            out,
            format=ext,
            dpi=dpi,
            bbox_inches="tight",
            facecolor=FACE,
            edgecolor="none",
        )
        saved.append(out)
        print(f"saved {out}")
    plt.close(fig)
    return saved


def despine(ax, right: bool = False) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(right)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK)
        ax.spines[side].set_linewidth(0.8)
    if right:
        ax.spines["right"].set_color(INK)
        ax.spines["right"].set_linewidth(0.8)
    ax.tick_params(colors=INK, length=3, width=0.7)


def box_spines(ax) -> None:
    """Keep a full frame (confusion matrix)."""
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color(INK)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=INK, length=3, width=0.7)
