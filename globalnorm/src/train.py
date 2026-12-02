"""Training loops: source-only, DANN/CDAN/KAN-DANN, MCD.

Protocol (Codex-compliant unsupervised DA):
- Classification loss: source train only (no target labels in training).
- Domain loss: source vs target unlabeled only; GRL applies lambda (no extra alpha on loss).
- Model selection + early stopping: source validation accuracy (patience in config).
- Target test: evaluated once after loading the best checkpoint.
"""

from __future__ import annotations

import csv
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm

import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config as C
from src.dataset import DALoaders
from src.evaluate import evaluate
from src.models import build_model
from src.models.networks import coral_loss
from src.utils import AverageMeter, ensure_dirs, get_device, lambda_schedule, save_json, set_seed


def _forever(loader):
    while True:
        for batch in loader:
            yield batch


def _eval_source(model, loaders: DALoaders, device, epoch, loss, alpha, mcd: bool = False) -> dict:
    src = evaluate(model, loaders.source_val, device, loaders.n_classes, mcd=mcd)
    row = {
        "epoch": epoch,
        "loss": float(loss),
        "alpha": float(alpha),
        "src_val_acc": src["accuracy"],
    }
    print(
        f"  epoch {epoch:03d}  loss={loss:.4f}  λ={alpha:.3f}  "
        f"src_val={src['accuracy']:.3f}"
    )
    return row


def _eval_target_test(model, loaders: DALoaders, device, mcd: bool = False) -> dict:
    return evaluate(model, loaders.target_test, device, loaders.n_classes, mcd=mcd)


def _maybe_update_best(best: dict, row: dict, model) -> tuple[dict, bool]:
    improved = row["src_val_acc"] > best["score"]
    if improved:
        best = {
            "score": row["src_val_acc"],
            "epoch": row["epoch"],
            "state": {k: v.cpu() for k, v in model.state_dict().items()},
            "train_row": dict(row),
        }
    return best, improved


def _finalize_best(model, loaders: DALoaders, device, best: dict, mcd: bool = False) -> dict:
    model.load_state_dict(best["state"])
    tgt = _eval_target_test(model, loaders, device, mcd=mcd)
    metrics = {
        **best["train_row"],
        "tgt_test_acc": tgt["accuracy"],
        "tgt_precision": tgt["precision"],
        "tgt_recall": tgt["recall"],
        "tgt_f1": tgt["f1"],
        "tgt_confusion": tgt.get("confusion"),
        "tgt_per_class_recall": tgt.get("per_class_recall"),
        "tgt_per_class_support": tgt.get("per_class_support"),
    }
    return {"epoch": best["epoch"], "state": best["state"], "metrics": metrics}


def _train_loop(
    model,
    loaders: DALoaders,
    device,
    epochs: int,
    lr: float,
    log_cb=None,
    mcd: bool = False,
    train_step_fn=None,
    weight_decay: float | None = None,
    patience: int | None = None,
):
    if train_step_fn is None:
        raise ValueError("train_step_fn is required")

    weight_decay = C.WEIGHT_DECAY if weight_decay is None else weight_decay
    patience = C.EARLY_STOP_PATIENCE if patience is None else patience
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    history = []
    best = {"score": -1.0}
    wait = 0

    for epoch in range(1, epochs + 1):
        model.train()
        alpha = 0.0 if mcd else lambda_schedule(epoch - 1, epochs, C.LAMBDA_SCHEDULE)
        loss_m = AverageMeter()
        train_step_fn(model, loaders, device, epoch, alpha, opt, loss_m)

        row = _eval_source(model, loaders, device, epoch, loss_m.avg, alpha, mcd=mcd)
        history.append(row)
        if log_cb:
            log_cb(row)

        best, improved = _maybe_update_best(best, row, model)
        if improved:
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                print(f"  early stop @ epoch {epoch} (patience={patience}, best src_val={best['score']:.3f})", flush=True)
                break

    if best["score"] < 0:
        raise RuntimeError("No training epoch completed; cannot select a checkpoint.")

    final = _finalize_best(model, loaders, device, best, mcd=mcd)
    print(
        f"  best epoch={final['epoch']} (src_val={final['metrics']['src_val_acc']:.3f})  "
        f"tgt_test={final['metrics']['tgt_test_acc']:.3f}  f1={final['metrics']['tgt_f1']:.3f}",
        flush=True,
    )
    return history, final


def _source_step(model, loaders, device, epoch, alpha, opt, loss_m):
    del epoch, alpha
    for x, y, _ in tqdm(loaders.source_train, desc="src", leave=False):
        x, y = x.to(device), y.to(device)
        logits, _, _ = model(x, alpha=0.0)
        loss = F.cross_entropy(logits, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        loss_m.update(loss.item(), x.size(0))


def _dann_step(model, loaders, device, epoch, alpha, opt, loss_m):
    del epoch
    bce = torch.nn.BCEWithLogitsLoss()
    tgt_u = _forever(loaders.target_unlabeled)
    for x_s, y_s, _ in tqdm(loaders.source_train, desc="da", leave=False):
        x_t, _, _ = next(tgt_u)
        x_s, y_s = x_s.to(device), y_s.to(device)
        x_t = x_t.to(device)

        y_s_hat, d_s, _ = model(x_s, alpha=alpha)
        _, d_t, _ = model(x_t, alpha=alpha)

        loss_cls = F.cross_entropy(y_s_hat, y_s)
        # Keep the protocol convention source=0, target=1.
        zeros = torch.zeros(d_s.size(0), 1, device=device)
        ones = torch.ones(d_t.size(0), 1, device=device)
        loss_dom = bce(d_s, zeros) + bce(d_t, ones)
        loss = loss_cls + loss_dom

        opt.zero_grad()
        loss.backward()
        opt.step()
        loss_m.update(loss.item(), x_s.size(0))


def _coral_step(model, loaders, device, epoch, alpha, opt, loss_m, coral_weight: float):
    del epoch, alpha
    tgt_u = _forever(loaders.target_unlabeled)
    for x_s, y_s, _ in tqdm(loaders.source_train, desc="coral", leave=False):
        x_t, _, _ = next(tgt_u)
        x_s, y_s = x_s.to(device), y_s.to(device)
        x_t = x_t.to(device)
        logits, _, feat_s = model(x_s, alpha=0.0)
        _, _, feat_t = model(x_t, alpha=0.0)
        loss_cls = F.cross_entropy(logits, y_s)
        loss = loss_cls + float(coral_weight) * coral_loss(feat_s, feat_t)
        opt.zero_grad()
        loss.backward()
        opt.step()
        loss_m.update(loss.item(), x_s.size(0))


def train_source_only(
    model, loaders: DALoaders, device, epochs, lr, log_cb=None,
    weight_decay: float | None = None, patience: int | None = None,
):
    return _train_loop(
        model, loaders, device, epochs, lr, log_cb, mcd=False, train_step_fn=_source_step,
        weight_decay=weight_decay, patience=patience,
    )


def train_dann(
    model, loaders: DALoaders, device, epochs, lr, log_cb=None,
    weight_decay: float | None = None, patience: int | None = None,
):
    return _train_loop(
        model, loaders, device, epochs, lr, log_cb, mcd=False, train_step_fn=_dann_step,
        weight_decay=weight_decay, patience=patience,
    )


def train_mcd(
    model, loaders: DALoaders, device, epochs, lr, log_cb=None,
    weight_decay: float | None = None, patience: int | None = None,
):
    wd = C.WEIGHT_DECAY if weight_decay is None else weight_decay
    patience = C.EARLY_STOP_PATIENCE if patience is None else patience
    opt_f = torch.optim.Adam(model.feature.parameters(), lr=lr, weight_decay=wd)
    opt_c = torch.optim.Adam(
        list(model.c1.parameters()) + list(model.c2.parameters()),
        lr=lr,
        weight_decay=wd,
    )
    tgt_u = _forever(loaders.target_unlabeled)
    history = []
    best = {"score": -1.0}
    wait = 0

    for epoch in range(1, epochs + 1):
        model.train()
        loss_m = AverageMeter()
        for x_s, y_s, _ in tqdm(loaders.source_train, desc=f"ep{epoch:03d} mcd", leave=False):
            x_t, _, _ = next(tgt_u)
            x_s, y_s = x_s.to(device), y_s.to(device)
            x_t = x_t.to(device)

            feat_s = model.feature(x_s)
            loss_a = F.cross_entropy(model.c1(feat_s), y_s) + F.cross_entropy(model.c2(feat_s), y_s)
            opt_f.zero_grad()
            opt_c.zero_grad()
            loss_a.backward()
            opt_f.step()
            opt_c.step()

            feat_s = model.feature(x_s)
            feat_t = model.feature(x_t)
            loss_cls = F.cross_entropy(model.c1(feat_s), y_s) + F.cross_entropy(model.c2(feat_s), y_s)
            p1 = F.softmax(model.c1(feat_t), dim=1)
            p2 = F.softmax(model.c2(feat_t), dim=1)
            loss_dis = (p1 - p2).abs().mean()
            loss_b = loss_cls - loss_dis
            opt_c.zero_grad()
            loss_b.backward()
            opt_c.step()

            feat_t = model.feature(x_t)
            p1 = F.softmax(model.c1(feat_t), dim=1)
            p2 = F.softmax(model.c2(feat_t), dim=1)
            loss_c = (p1 - p2).abs().mean()
            opt_f.zero_grad()
            loss_c.backward()
            opt_f.step()
            loss_m.update((loss_a + loss_c).item(), x_s.size(0))

        row = _eval_source(model, loaders, device, epoch, loss_m.avg, 0.0, mcd=True)
        history.append(row)
        if log_cb:
            log_cb(row)

        best, improved = _maybe_update_best(best, row, model)
        if improved:
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                print(f"  early stop @ epoch {epoch} (patience={patience}, best src_val={best['score']:.3f})", flush=True)
                break

    if best["score"] < 0:
        raise RuntimeError("No training epoch completed; cannot select a checkpoint.")

    final = _finalize_best(model, loaders, device, best, mcd=True)
    print(
        f"  best epoch={final['epoch']} (src_val={final['metrics']['src_val_acc']:.3f})  "
        f"tgt_test={final['metrics']['tgt_test_acc']:.3f}  f1={final['metrics']['tgt_f1']:.3f}",
        flush=True,
    )
    return history, final


def train_coral(
    model, loaders: DALoaders, device, epochs, lr, coral_weight: float, log_cb=None,
    weight_decay: float | None = None, patience: int | None = None,
):
    step = lambda m, l, d, e, a, o, lm: _coral_step(m, l, d, e, a, o, lm, coral_weight)
    return _train_loop(
        model, loaders, device, epochs, lr, log_cb, mcd=False, train_step_fn=step,
        weight_decay=weight_decay, patience=patience,
    )


def run_train(
    method: str,
    task: str,
    seed: int = C.SEED,
    split_seed: int | None = None,
    train_seed: int | None = None,
    epochs: int | None = None,
    lr: float | None = None,
    force_train: bool = False,
    kan_grid: int | None = None,
    kan_order: int | None = None,
    kan_grid_head: int | None = None,
    coral_weight: float | None = None,
    experiment_suite: str = "single_run",
    experiment_family: str = "multi_split",
):
    from src.experiment import run_experiment
    from src.protocol import RunConfig

    ss = split_seed if split_seed is not None else seed
    ts = train_seed if train_seed is not None else seed
    cfg = RunConfig(
        method=method,
        task=task,
        split_seed=ss,
        train_seed=ts,
        epochs=epochs or C.EPOCHS,
        lr=lr or C.LR,
        kan_grid=kan_grid or C.KAN_GRID,
        kan_grid_head=kan_grid_head or C.KAN_GRID_HEAD,
        kan_order=kan_order or C.KAN_SPLINE_ORDER,
        coral_weight=coral_weight if coral_weight is not None else C.CORAL_WEIGHT,
        experiment_suite=experiment_suite,
        experiment_family=experiment_family,
    )
    return run_experiment(cfg, force_train=force_train)
