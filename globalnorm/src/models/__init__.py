from __future__ import annotations

import copy

import torch.nn as nn

from .kan import KANLinear
from .networks import (
    CDAN,
    CDANConcat,
    CDANMultilinear,
    DANN,
    FeatureExtractor,
    MCD,
    SourceOnly,
    grl,
)
from .tft import TFTExtractor

__all__ = [
    "KANLinear",
    "FeatureExtractor",
    "TFTExtractor",
    "SourceOnly",
    "DANN",
    "CDAN",
    "CDANConcat",
    "CDANMultilinear",
    "MCD",
    "grl",
    "build_model",
    "count_params",
    "search_matched_mlp_hidden",
    "kan_dann_param_count",
]


def count_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def kan_dann_param_count(
    num_classes: int,
    kan_grid: int = 5,
    kan_grid_head: int = 3,
    kan_order: int = 3,
) -> int:
    m = DANN(
        num_classes,
        head="kan",
        use_grl=True,
        grid=kan_grid,
        grid_head=kan_grid_head,
        order=kan_order,
    )
    return count_params(m)


def search_matched_mlp_hidden(
    num_classes: int,
    target_params: int,
    tol_pct: float = 5.0,
    kan_grid: int = 5,
    kan_grid_head: int = 3,
    kan_order: int = 3,
) -> tuple[tuple[int, int], int, float]:
    """Search (hidden1, hidden2) so DANN(mlp_matched) params are within tol_pct of KAN-DANN."""
    target = target_params or kan_dann_param_count(num_classes, kan_grid, kan_grid_head, kan_order)
    feat_dim = 128

    def head_params(h1: int, h2: int) -> int:
        # LayerNorm plus three affine layers, including biases.
        return (
            2 * feat_dim
            + feat_dim * h1 + h1
            + h1 * h2 + h2
            + h2 * num_classes + num_classes
        )

    probe = DANN(num_classes, head="mlp_matched", mlp_hidden=(64, 64))
    fixed_params = count_params(probe) - head_params(64, 64)
    initial_params = fixed_params + head_params(256, 200)
    best = ((256, 200), initial_params, abs(initial_params - target) / target * 100.0)
    for h1 in range(64, 401, 4):
        for h2 in range(64, 401, 4):
            n = fixed_params + head_params(h1, h2)
            delta = abs(n - target) / target * 100.0
            if delta < best[2]:
                best = ((h1, h2), n, delta)
    if best[2] > tol_pct:
        print(
            f"WARNING: best matched MLP hidden={best[0]} has {best[2]:.2f}% param delta "
            f"(target tol {tol_pct:.1f}%). params={best[1]} vs kan_dann={target}",
            flush=True,
        )
    return best[0], best[1], best[2]


_MLP_CACHE: dict[tuple[int, int, int, int], dict] = {}


def _matched_mlp_hidden(num_classes: int, kan_grid: int, kan_grid_head: int, kan_order: int) -> tuple[int, int]:
    key = (int(num_classes), int(kan_grid), int(kan_grid_head), int(kan_order))
    if key not in _MLP_CACHE:
        target = kan_dann_param_count(num_classes, kan_grid, kan_grid_head, kan_order)
        hidden, n_params, delta = search_matched_mlp_hidden(
            num_classes, target, tol_pct=5.0, kan_grid=kan_grid, kan_grid_head=kan_grid_head, kan_order=kan_order
        )
        _MLP_CACHE[key] = {
            "cache_key": list(key),
            "matched_hidden1": int(hidden[0]),
            "matched_hidden2": int(hidden[1]),
            "matched_mlp_params": n_params,
            "kan_dann_params": target,
            "param_delta_pct": delta,
        }
    info = _MLP_CACHE[key]
    return int(info["matched_hidden1"]), int(info["matched_hidden2"])


def matched_mlp_param_info(
    num_classes: int = 9,
    kan_grid: int = 5,
    kan_grid_head: int = 3,
    kan_order: int = 3,
) -> dict:
    _matched_mlp_hidden(num_classes, kan_grid, kan_grid_head, kan_order)
    key = (int(num_classes), int(kan_grid), int(kan_grid_head), int(kan_order))
    return copy.deepcopy(_MLP_CACHE[key])


def build_model(
    method: str,
    num_classes: int,
    kan_grid: int = 5,
    kan_grid_head: int = 3,
    kan_order: int = 3,
) -> nn.Module:
    kan_kw = dict(grid=kan_grid, grid_head=kan_grid_head, order=kan_order)
    if method == "source_cnn":
        return SourceOnly(num_classes, head="fc")
    if method == "source_kan":
        return SourceOnly(num_classes, head="kan", **kan_kw)
    if method == "dann_fc":
        return DANN(num_classes, head="fc")
    if method == "dann_fc_ln":
        return DANN(num_classes, head="fc_ln")
    if method == "dann_mlp_matched":
        hidden = _matched_mlp_hidden(num_classes, kan_grid, kan_grid_head, kan_order)
        return DANN(num_classes, head="mlp_matched", mlp_hidden=hidden)
    if method == "kan_dann":
        return DANN(num_classes, head="kan", use_grl=True, **kan_kw)
    if method == "kan_no_grl":
        return DANN(num_classes, head="kan", use_grl=False, **kan_kw)
    if method in ("cdan", "cdan_concat"):
        return CDANConcat(num_classes, head="fc")
    if method == "cdan_multilinear":
        return CDANMultilinear(num_classes, head="fc")
    if method == "deep_coral":
        return SourceOnly(num_classes, head="fc")
    if method == "mcd":
        return MCD(num_classes, head="fc")
    if method == "dann_tft":
        return DANN(num_classes, head="fc", feature=TFTExtractor(out_dim=128), feat_dim=128)
    raise ValueError(f"Unknown method: {method}")


def is_dann_family(method: str) -> bool:
    return method in {
        "dann_fc", "dann_fc_ln", "dann_mlp_matched", "kan_dann", "kan_no_grl",
        "cdan", "cdan_concat", "cdan_multilinear", "dann_tft",
    }


def is_source_only(method: str) -> bool:
    return method in ("source_cnn", "source_kan")


def uses_coral(method: str) -> bool:
    return method == "deep_coral"
