"""Extended baselines (Task 2). Checkpoints go to results/baselines/, not Paderborn ckpts."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch

import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config as C
from src.cwru import CWRU_SEEDS, CWRU_TASKS, build_cwru_dataloaders, raw_ready
from src.dataset import build_dataloaders
from src.models import build_model
from src.train import train_dann, train_source_only
from src.utils import ensure_dirs, get_device, save_json, set_seed

BASE_CKPT = C.RESULTS / "baselines" / "checkpoints"
BASE_LOGS = C.RESULTS / "baselines" / "logs"
BASE_CSV = C.RESULTS / "baselines_extended.csv"

SEEDS = list(CWRU_SEEDS)
PAD_TASKS = list(C.TASKS)
NEW_METHODS = ["dann_tft"]

CSV_FIELDS = [
    "dataset",
    "method",
    "task",
    "seed",
    "accuracy",
    "macro_f1",
    "target_precision",
    "target_recall",
    "source_val_acc",
    "best_epoch",
]


def _tag(dataset: str, method: str, task: str, seed: int) -> str:
    return f"{dataset}_{method}_task{task}_seed{seed}"


def _train_one(dataset: str, method: str, task: str, seed: int, loaders, epochs=None, lr=None) -> dict:
    epochs = epochs or C.EPOCHS
    lr = lr or C.LR
    set_seed(seed)
    device = get_device()
    model = build_model(
        method,
        loaders.n_classes,
        kan_grid=C.KAN_GRID,
        kan_grid_head=C.KAN_GRID_HEAD,
        kan_order=C.KAN_SPLINE_ORDER,
    ).to(device)

    tag = _tag(dataset, method, task, seed)
    ensure_dirs(BASE_CKPT, BASE_LOGS)
    csv_path = BASE_LOGS / f"{tag}.csv"
    fields = ["epoch", "loss", "alpha", "src_val_acc"]
    csv_file = open(csv_path, "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(csv_file, fieldnames=fields)
    writer.writeheader()

    def log_cb(row):
        writer.writerow({k: row[k] for k in fields})
        csv_file.flush()

    shift = C.TASKS[task]["shift"] if dataset == "paderborn" else CWRU_TASKS[task]["shift"]
    print(f"\n=== [{dataset}] {method} | Task {task} ({shift}) | seed={seed} | device={device} ===", flush=True)
    if method.startswith("source_"):
        _, best = train_source_only(model, loaders, device, epochs, lr, log_cb)
    else:
        _, best = train_dann(model, loaders, device, epochs, lr, log_cb)
    csv_file.close()

    ckpt = BASE_CKPT / f"{tag}.pt"
    torch.save(
        {
            "state_dict": best["state"],
            "metrics": best["metrics"],
            "method": method,
            "task": task,
            "seed": seed,
            "dataset": dataset,
        },
        ckpt,
    )
    summary = {
        "dataset": dataset,
        "method": method,
        "task": task,
        "seed": seed,
        "best_epoch": best["epoch"],
        "accuracy": best["metrics"]["tgt_test_acc"],
        "macro_f1": best["metrics"]["tgt_f1"],
        "target_precision": best["metrics"]["tgt_precision"],
        "target_recall": best["metrics"]["tgt_recall"],
        "source_val_acc": best["metrics"]["src_val_acc"],
        "checkpoint": str(ckpt),
        "log": str(csv_path),
    }
    save_json(summary, BASE_LOGS / f"{tag}.json")
    print(
        f"Best src_val={summary['source_val_acc']:.4f} @ epoch {summary['best_epoch']}  "
        f"tgt_test={summary['accuracy']:.4f} -> {ckpt}",
        flush=True,
    )
    return summary


def _write_csv(rows: list[dict]) -> None:
    BASE_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(BASE_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in CSV_FIELDS})


def _print_summary(rows: list[dict]) -> None:
    from collections import defaultdict

    groups = defaultdict(list)
    for r in rows:
        groups[(r["dataset"], r["method"], r["task"])].append(r)
    print("\n===== Extended baselines  mean ± std =====", flush=True)
    print(f"{'dataset':10s} {'method':12s} {'task':4s} n   acc                    f1", flush=True)
    for key, rs in sorted(groups.items()):
        acc = np.array([float(x["accuracy"]) for x in rs], dtype=np.float64)
        f1 = np.array([float(x["macro_f1"]) for x in rs], dtype=np.float64)
        ddof = 1 if len(rs) > 1 else 0
        print(
            f"{key[0]:10s} {key[1]:12s} {key[2]:4s} {len(rs):d}  "
            f"{acc.mean() * 100:6.2f} ± {acc.std(ddof=ddof) * 100:.2f}   "
            f"{f1.mean() * 100:6.2f} ± {f1.std(ddof=ddof) * 100:.2f}",
            flush=True,
        )


def run_baselines(
    methods: list[str] | None = None,
    datasets: list[str] | None = None,
    seeds: list[int] | None = None,
    skip_existing: bool = True,
) -> list[dict]:
    methods = methods or list(NEW_METHODS)
    datasets = datasets or ["paderborn", "cwru"]
    seeds = seeds or list(SEEDS)
    jobs = []
    if "paderborn" in datasets:
        for seed in seeds:
            for task in PAD_TASKS:
                for method in methods:
                    jobs.append(("paderborn", method, task, seed))
    if "cwru" in datasets:
        if not raw_ready():
            print("skip CWRU: data/cwru/raw is incomplete", flush=True)
        else:
            for seed in seeds:
                for task in CWRU_TASKS:
                    for method in methods:
                        jobs.append(("cwru", method, task, seed))

    rows = []
    total = len(jobs)
    for k, (dataset, method, task, seed) in enumerate(jobs, 1):
        tag = _tag(dataset, method, task, seed)
        logj = BASE_LOGS / f"{tag}.json"
        ckpt = BASE_CKPT / f"{tag}.pt"
        if skip_existing and logj.exists() and ckpt.exists():
            with open(logj, encoding="utf-8") as f:
                rows.append(json.load(f))
            print(f"[{k}/{total}] skip {tag}", flush=True)
            continue
        print(f"[{k}/{total}] train {tag}", flush=True)
        if dataset == "paderborn":
            loaders = build_dataloaders(task, seed=seed)
        else:
            loaders = build_cwru_dataloaders(task, seed)
        rows.append(_train_one(dataset, method, task, seed, loaders))
        _write_csv(rows)

    _write_csv(rows)
    _print_summary(rows)
    print(f"Wrote {BASE_CSV}", flush=True)
    return rows
