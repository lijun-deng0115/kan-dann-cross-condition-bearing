"""Metrics on a loader: Accuracy / Precision / Recall / F1."""

from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


@torch.no_grad()
def collect_preds(model, loader, device, mcd: bool = False):
    model.eval()
    ys, ps, feats = [], [], []
    for batch in loader:
        x, y = batch[0].to(device), batch[1].to(device)
        out = model(x, alpha=0.0)
        if mcd:
            y1, y2, feat = out
            logits = (y1 + y2) / 2
        else:
            logits, _, feat = out
        pred = logits.argmax(dim=1)
        ys.append(y.cpu().numpy())
        ps.append(pred.cpu().numpy())
        feats.append(feat.cpu().numpy())
    y_true = np.concatenate(ys)
    y_pred = np.concatenate(ps)
    features = np.concatenate(feats)
    return y_true, y_pred, features


def compute_metrics(y_true, y_pred, num_classes: int) -> dict:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    support = cm.sum(axis=1)
    per_class_recall = np.divide(
        np.diag(cm), support, out=np.zeros(num_classes, dtype=float), where=support > 0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "confusion": cm.tolist(),
        "per_class_recall": per_class_recall.tolist(),
        "per_class_support": support.astype(int).tolist(),
    }


@torch.no_grad()
def evaluate(model, loader, device, num_classes: int, mcd: bool = False) -> dict:
    y_true, y_pred, _ = collect_preds(model, loader, device, mcd=mcd)
    return compute_metrics(y_true, y_pred, num_classes)
