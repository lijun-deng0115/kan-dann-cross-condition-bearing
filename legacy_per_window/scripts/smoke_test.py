"""Forward-pass smoke test (no real dataset required)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

import config as C
from src.models import build_model
from src.models.kan import KANLinear
from src.utils import get_device


def main():
    device = get_device()
    x = torch.randn(8, 1, C.WINDOW, device=device)
    kan = KANLinear(16, 4, grid_size=5, spline_order=3).to(device)
    y = kan(torch.randn(8, 16, device=device))
    assert y.shape == (8, 4)

    for method in C.ALL_METHODS:
        model = build_model(method, C.NUM_CLASSES).to(device)
        model.train()
        out = model(x, alpha=0.5)
        if method == "mcd":
            y1, y2, feat = out
            assert y1.shape == (8, C.NUM_CLASSES) and y2.shape == y1.shape
        else:
            logits, domain, feat = out
            assert logits.shape == (8, C.NUM_CLASSES)
            assert feat.shape == (8, 128)
            if domain is not None:
                assert domain.shape[0] == 8
        print(f"OK  {method:12s}  feat={tuple(feat.shape)}")
    print(f"device={device}  smoke test passed")


if __name__ == "__main__":
    main()
