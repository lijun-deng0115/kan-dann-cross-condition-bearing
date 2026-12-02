"""Unified results pipeline: raw JSON -> aggregate -> tables."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config as C
from src.protocol import (
    PROTOCOL_VERSION,
    protocol_logs,
    protocol_tables,
    suite_root,
    validate_run_metrics,
)
from src.utils import load_json, save_json


CONFIG_FIELDS = (
    "learning_rate", "weight_decay", "batch_size", "maximum_epochs", "patience",
    "optimizer", "matched_hidden1", "matched_hidden2", "config_fingerprint",
)


def load_run_jsons(
    logs_dir: Path | None = None,
    protocol_version: str = PROTOCOL_VERSION,
    experiment_suite: str | None = None,
) -> list[dict]:
    if logs_dir is None:
        if experiment_suite is None:
            raise ValueError("load_run_jsons requires logs_dir or experiment_suite")
        logs_dir = protocol_logs(protocol_version, experiment_suite)
    logs_dir = Path(logs_dir)
    if not logs_dir.exists():
        return []
    rows = []
    for p in sorted(logs_dir.glob("*.json")):
        if p.name.startswith("train_norm") or p.name.endswith("_summary.json") or p.name.endswith("_runs.json"):
            continue
        try:
            data = load_json(p)
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict) or data.get("protocol_version") != protocol_version:
            continue
        if experiment_suite is not None and data.get("experiment_suite") != experiment_suite:
            continue
        validate_run_metrics(data, require_checkpoint=False)
        rows.append(data)
    return rows


def _group_key(r: dict) -> tuple:
    """Aggregate key: always includes suite; split_seed only for fixed_split family."""
    family = r.get("experiment_family", "multi_split")
    base = (
        r.get("experiment_suite"),
        family,
        r.get("method"),
        r.get("task"),
        r.get("dataset", "paderborn"),
        int(r.get("kan_grid", C.KAN_GRID)),
        int(r.get("kan_order", C.KAN_SPLINE_ORDER)),
        int(r.get("kan_grid_head", C.KAN_GRID_HEAD)),
        float(r.get("coral_weight", C.CORAL_WEIGHT)),
        r.get("config_fingerprint"),
    )
    if family == "fixed_split":
        return base + (int(r.get("split_seed", C.SEED)),)
    return base


def aggregate_multiseed_runs(rows: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        if not r.get("experiment_suite"):
            continue
        groups[_group_key(r)].append(r)

    out = []
    for key, rs in sorted(groups.items()):
        rs = sorted(rs, key=lambda x: int(x.get("train_seed", x.get("seed", 0))))
        seeds = [int(x.get("train_seed", x.get("seed"))) for x in rs]
        if len(seeds) != len(set(seeds)):
            raise ValueError(f"Duplicate train_seed in aggregate group {key}: {seeds}")
        for field in CONFIG_FIELDS:
            values = {json_safe_value(x.get(field)) for x in rs}
            if len(values) != 1:
                raise ValueError(f"Inconsistent {field} in aggregate group {key}: {values}")
        acc = np.array([float(x["target_acc"]) for x in rs], dtype=np.float64)
        f1 = np.array([float(x["target_f1"]) for x in rs], dtype=np.float64)
        precision = np.array([float(x["target_precision"]) for x in rs], dtype=np.float64)
        recall = np.array([float(x["target_recall"]) for x in rs], dtype=np.float64)
        src = np.array([float(x["source_val_acc"]) for x in rs], dtype=np.float64)
        if not all(np.isfinite(x).all() for x in (acc, f1, precision, recall, src)):
            raise ValueError(f"NaN/inf metric in aggregate group {key}")
        n = len(rs)
        ddof = 1 if n > 1 else 0
        family = rs[0].get("experiment_family", "multi_split")
        split_seed = rs[0].get("split_seed") if family == "fixed_split" else None
        out.append(
            {
                "experiment_suite": key[0],
                "experiment_family": family,
                "method": key[2],
                "task": key[3],
                "dataset": key[4],
                "kan_grid": key[5],
                "kan_order": key[6],
                "kan_grid_head": key[7],
                "coral_weight": key[8],
                "config_fingerprint": key[9],
                "split_seed": split_seed,
                "protocol_version": rs[0].get("protocol_version", PROTOCOL_VERSION),
                "mean_target_acc": float(acc.mean()),
                "std_target_acc": float(acc.std(ddof=ddof)),
                "mean_target_f1": float(f1.mean()),
                "std_target_f1": float(f1.std(ddof=ddof)),
                "mean_target_precision": float(precision.mean()),
                "std_target_precision": float(precision.std(ddof=ddof)),
                "mean_target_recall": float(recall.mean()),
                "std_target_recall": float(recall.std(ddof=ddof)),
                "mean_source_val_acc": float(src.mean()),
                "std_source_val_acc": float(src.std(ddof=ddof)),
                "n_seeds": n,
                "train_seeds": seeds,
                "complete": set(seeds) == set(expected_seeds(key[0])),
                "per_seed": rs,
            }
        )
    return out


def json_safe_value(value):
    if isinstance(value, list):
        return tuple(value)
    if isinstance(value, dict):
        return json.dumps(value, sort_keys=True, separators=(",", ":"))
    return value


def expected_seeds(experiment_suite: str) -> list[int]:
    if experiment_suite in {
        "main_multisplit", "record_grouped_main", "record_grouped_factorial",
        "record_grouped_external",
    }:
        return list(C.PAPER_SEEDS)
    if experiment_suite == "fixed_split_stability":
        return list(C.STABILITY_TRAIN_SEEDS)
    if experiment_suite == "kan_sensitivity":
        return list(C.KAN_SENSITIVITY_SEEDS)
    return []


def validate_paper_suite(rows: list[dict]) -> list[dict]:
    if not rows:
        raise ValueError("main_multisplit contains no completed runs")
    for row in rows:
        if row.get("experiment_suite") != "main_multisplit":
            raise ValueError("Paper suite contains a non-main_multisplit record")
        if row.get("protocol_version") != PROTOCOL_VERSION:
            raise ValueError("Paper suite protocol version mismatch")
        if row.get("complete") is not True:
            raise ValueError(
                f"Incomplete paper group {row.get('method')}/{row.get('task')}: "
                f"seeds={row.get('train_seeds')}"
            )
    actual_keys = {(r["method"], r["task"]) for r in rows}
    expected_keys = {(m, t) for m in C.EXTRA_METHODS for t in C.TASKS}
    if actual_keys != expected_keys or len(rows) != len(expected_keys):
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys)
        raise ValueError(
            f"Paper suite method/task coverage mismatch; missing={missing}, extra={extra}, "
            f"groups={len(rows)}, expected_groups={len(expected_keys)}"
        )
    return rows


def write_runs_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    fields = [
        "method", "task", "dataset", "split_seed", "train_seed", "protocol_version",
        "experiment_suite", "experiment_family",
        "target_acc", "target_f1", "target_precision", "target_recall",
        "source_val_acc", "best_epoch", "parameter_count",
        "kan_grid", "kan_order", "kan_grid_head", "coral_weight",
        "config_fingerprint", "completed",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            row = dict(r)
            row.setdefault("train_seed", row.get("seed"))
            w.writerow(row)


def write_summary_csv(agg: list[dict], path: Path) -> None:
    if not agg:
        return
    fields = [
        "experiment_suite", "experiment_family",
        "method", "task", "dataset", "split_seed",
        "kan_grid", "kan_order", "kan_grid_head", "n_seeds", "train_seeds",
        "coral_weight", "config_fingerprint", "complete",
        "mean_target_acc", "std_target_acc",
        "mean_target_f1", "std_target_f1",
        "mean_target_precision", "std_target_precision",
        "mean_target_recall", "std_target_recall",
        "mean_source_val_acc", "std_source_val_acc",
        "protocol_version",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in agg:
            row = {k: r.get(k) for k in fields}
            row["train_seeds"] = ",".join(str(s) for s in r.get("train_seeds", []))
            w.writerow(row)


def pipeline_aggregate(
    protocol_version: str = PROTOCOL_VERSION,
    experiment_suite: str | None = None,
) -> dict:
    if experiment_suite is None:
        raise ValueError("pipeline_aggregate requires experiment_suite")
    root = suite_root(experiment_suite, protocol_version)
    logs = protocol_logs(protocol_version, experiment_suite)
    tables = protocol_tables(protocol_version, experiment_suite)
    tables.mkdir(parents=True, exist_ok=True)

    rows = load_run_jsons(logs, protocol_version, experiment_suite)
    save_json(rows, logs / "all_runs.json")
    write_runs_csv(rows, root / f"all_runs_{experiment_suite}.csv")

    agg = aggregate_multiseed_runs(rows)
    save_json(agg, logs / f"summary_{experiment_suite}.json")
    write_summary_csv(agg, tables / f"summary_{experiment_suite}.csv")
    return {"raw": rows, "aggregate": agg, "root": str(root), "experiment_suite": experiment_suite}


def load_suite_summary(
    experiment_suite: str,
    protocol_version: str = PROTOCOL_VERSION,
) -> list[dict]:
    """Load aggregated summary JSON for one experiment suite."""
    path = protocol_logs(protocol_version, experiment_suite) / f"summary_{experiment_suite}.json"
    if not path.exists():
        return []
    data = load_json(path)
    return data if isinstance(data, list) else []
