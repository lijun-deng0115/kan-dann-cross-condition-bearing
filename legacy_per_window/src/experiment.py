"""Unified experiment runner with per-window normalization metadata and paths."""

from __future__ import annotations

import csv
import os
from pathlib import Path

import torch

import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config as C
from src.dataset import build_dataloaders, load_train_global_norm
from src.models import (
    build_model,
    count_params,
    is_dann_family,
    is_source_only,
    kan_dann_param_count,
    matched_mlp_param_info,
    uses_coral,
)
from src.protocol import (
    RunConfig,
    build_summary,
    protocol_checkpoints,
    protocol_logs,
    should_skip_run,
)
from src.train import train_dann, train_mcd, train_source_only, train_coral
from src.utils import atomic_save_json, ensure_dirs, get_device, set_seed


def _param_metadata(method: str, model, cfg: RunConfig) -> tuple[int, float | None]:
    n = count_params(model)
    delta = None
    if method != "kan_dann":
        ref = kan_dann_param_count(C.NUM_CLASSES, cfg.kan_grid, cfg.kan_grid_head, cfg.kan_order)
        delta = (n - ref) / ref * 100.0
    else:
        delta = 0.0
    return n, delta


def run_experiment(cfg: RunConfig, force_train: bool = False) -> dict:
    ckpt_path, json_path, csv_path = cfg.paths()
    if should_skip_run(json_path, cfg, ckpt_path, force_train):
        from src.utils import load_json

        print(f"skip {cfg.tag()} (valid checkpoint exists)", flush=True)
        return load_json(json_path)

    ensure_dirs(ckpt_path.parent, json_path.parent)
    set_seed(cfg.train_seed)
    device = get_device()
    logs_dir = protocol_logs(cfg.protocol_version, cfg.experiment_suite)
    loaders = build_dataloaders(
        cfg.task,
        split_seed=cfg.split_seed,
        train_seed=cfg.train_seed,
        logs_dir=logs_dir,
        batch_size=cfg.batch_size,
    )
    model = build_model(
        cfg.method,
        loaders.n_classes,
        kan_grid=cfg.kan_grid,
        kan_grid_head=cfg.kan_grid_head,
        kan_order=cfg.kan_order,
    ).to(device)

    fields = ["epoch", "loss", "alpha", "src_val_acc"]
    partial_csv = csv_path.with_suffix(".partial.csv")
    csv_file = open(partial_csv, "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(csv_file, fieldnames=fields)
    writer.writeheader()

    def log_cb(row):
        writer.writerow({k: row[k] for k in fields})
        csv_file.flush()

    shift = C.TASKS[cfg.task]["shift"]
    print(
        f"\n=== {cfg.method} | Task {cfg.task} ({shift}) | "
        f"split={cfg.split_seed} train={cfg.train_seed} | device={device} ===",
        flush=True,
    )

    train_kw = dict(
        weight_decay=cfg.weight_decay,
        patience=cfg.patience,
    )
    try:
        if uses_coral(cfg.method):
            _, best = train_coral(
                model, loaders, device, cfg.epochs, cfg.lr, cfg.coral_weight, log_cb, **train_kw
            )
        elif is_source_only(cfg.method):
            _, best = train_source_only(model, loaders, device, cfg.epochs, cfg.lr, log_cb, **train_kw)
        elif cfg.method == "mcd":
            _, best = train_mcd(model, loaders, device, cfg.epochs, cfg.lr, log_cb, **train_kw)
        elif is_dann_family(cfg.method):
            _, best = train_dann(model, loaders, device, cfg.epochs, cfg.lr, log_cb, **train_kw)
        else:
            raise ValueError(f"No training path for method {cfg.method}")
    finally:
        csv_file.close()
    os.replace(partial_csv, csv_path)

    train_norm = load_train_global_norm(cfg.task, cfg.split_seed, logs_dir=logs_dir)
    param_count, param_delta = _param_metadata(cfg.method, model, cfg)
    matched_info = cfg.matched_mlp_info()
    checkpoint = {
            **cfg.expected_metadata(),
            "state_dict": best["state"],
            "metrics": best["metrics"],
            "train_norm": train_norm,
            "parameter_count": param_count,
            "matched_mlp_info": matched_info,
        }
    tmp_ckpt = ckpt_path.with_name(f"{ckpt_path.name}.tmp.{os.getpid()}")
    try:
        torch.save(checkpoint, tmp_ckpt)
        try:
            verified = torch.load(tmp_ckpt, map_location="cpu", weights_only=False)
        except TypeError:
            verified = torch.load(tmp_ckpt, map_location="cpu")
        if not isinstance(verified, dict) or "state_dict" not in verified or "metrics" not in verified:
            raise RuntimeError(f"Checkpoint verification failed: {tmp_ckpt}")
        os.replace(tmp_ckpt, ckpt_path)
    finally:
        if tmp_ckpt.exists():
            tmp_ckpt.unlink()

    summary = build_summary(
        cfg,
        best,
        param_count,
        param_delta,
        train_norm,
        {
            "checkpoint": str(ckpt_path),
            "log": str(csv_path),
            "summary_json": str(json_path),
        },
        actual_counts=loaders.split_indices["actual_counts"],
    )
    if cfg.method == "dann_mlp_matched":
        summary["matched_mlp_info"] = matched_info
    if cfg.method == "deep_coral":
        summary["coral_weight"] = float(cfg.coral_weight)
    atomic_save_json(summary, json_path)
    print(
        f"Best src_val={summary['source_val_acc']:.4f} @ epoch {summary['best_epoch']}  "
        f"tgt_test={summary['target_acc']:.4f}  params={param_count:,}  -> {ckpt_path}",
        flush=True,
    )
    return summary


def run_experiment_legacy(
    method: str,
    task: str,
    seed: int = C.SEED,
    epochs: int | None = None,
    lr: float | None = None,
    force_train: bool = False,
) -> dict:
    """Backward-compatible wrapper writing to results/uda_srcval_per_window/."""
    cfg = RunConfig(
        method=method,
        task=task,
        split_seed=seed,
        train_seed=seed,
        epochs=epochs or C.EPOCHS,
        lr=lr or C.LR,
        experiment_suite="single_run",
    )
    return run_experiment(cfg, force_train=force_train)
