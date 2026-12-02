"""Experiment protocol: paths, metadata, skip-existing validation."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import config as C


PROTOCOL_VERSION = "uda_srcval_globalnorm"
NORMALIZATION = "source_train_global_zscore"

VALID_EXPERIMENT_SUITES = (
    "main_multisplit",
    "record_grouped_main",
    "record_grouped_factorial",
    "record_grouped_external",
    "fixed_split_stability",
    "kan_sensitivity",
    "single_run",
    "short_validation",
)


def protocol_root(version: str | None = None) -> Path:
    return C.RESULTS / (version or PROTOCOL_VERSION)


def suite_root(suite: str, version: str | None = None) -> Path:
    if suite not in VALID_EXPERIMENT_SUITES:
        raise ValueError(f"Unknown experiment_suite {suite!r}, choose from {VALID_EXPERIMENT_SUITES}")
    return protocol_root(version) / suite


def protocol_checkpoints(version: str | None = None, suite: str | None = None) -> Path:
    if suite:
        return suite_root(suite, version) / "checkpoints"
    return protocol_root(version) / "checkpoints"


def protocol_logs(version: str | None = None, suite: str | None = None) -> Path:
    if suite:
        return suite_root(suite, version) / "logs"
    return protocol_root(version) / "logs"


def protocol_figures(version: str | None = None, suite: str | None = None) -> Path:
    if suite:
        return suite_root(suite, version) / "figures"
    return protocol_root(version) / "figures"


def protocol_tables(version: str | None = None, suite: str | None = None) -> Path:
    if suite:
        return suite_root(suite, version) / "tables"
    return protocol_root(version) / "tables"


@dataclass
class RunConfig:
    method: str
    task: str
    dataset: str = "paderborn"
    split_seed: int = C.SEED
    train_seed: int = C.SEED
    protocol_version: str = PROTOCOL_VERSION
    kan_grid: int = C.KAN_GRID
    kan_grid_head: int = C.KAN_GRID_HEAD
    kan_order: int = C.KAN_SPLINE_ORDER
    coral_weight: float = C.CORAL_WEIGHT
    epochs: int = C.EPOCHS
    lr: float = C.LR
    weight_decay: float = C.WEIGHT_DECAY
    batch_size: int = C.BATCH_SIZE
    patience: int = C.EARLY_STOP_PATIENCE
    experiment_suite: str = "main_multisplit"
    # multi_split: vary split per train seed (8-seed main table); aggregate over train_seed
    # fixed_split: constant split_seed (stability/sensitivity); aggregate within same split_seed
    experiment_family: str = "multi_split"
    split_strategy: str = "window_random"

    def __post_init__(self) -> None:
        if self.dataset != "paderborn":
            raise NotImplementedError(
                "Unified runner currently supports only Paderborn; "
                "use the dedicated CWRU runner."
            )
        if self.experiment_suite not in VALID_EXPERIMENT_SUITES:
            raise ValueError(
                f"Unknown experiment_suite {self.experiment_suite!r}, choose from {VALID_EXPERIMENT_SUITES}"
            )
        if self.split_strategy not in {"window_random", "record_grouped"}:
            raise ValueError("split_strategy must be 'window_random' or 'record_grouped'")

    def matched_mlp_info(self) -> dict[str, Any]:
        target_by_method = {
            "source_mlp_matched": "source_kan",
            "dann_mlp_matched": "kan_dann",
            "cdan_multilinear_mlp_matched": "cdan_multilinear_kan",
        }
        target_name = target_by_method.get(self.method)
        if target_name is None:
            return {}
        from src.models import matched_mlp_param_info

        return matched_mlp_param_info(
            C.NUM_CLASSES, self.kan_grid, self.kan_grid_head, self.kan_order, target_name
        )

    def canonical_config(self) -> dict[str, Any]:
        info = self.matched_mlp_info()
        config = {
            "method": self.method,
            "dataset": self.dataset,
            "normalization": NORMALIZATION,
            "protocol_version": self.protocol_version,
            "experiment_suite": self.experiment_suite,
            "experiment_family": self.experiment_family,
            "kan_grid": int(self.kan_grid),
            "kan_grid_head": int(self.kan_grid_head),
            "kan_order": int(self.kan_order),
            "coral_weight": float(self.coral_weight),
            "optimizer": "Adam",
            "learning_rate": float(self.lr),
            "weight_decay": float(self.weight_decay),
            "batch_size": int(self.batch_size),
            "maximum_epochs": int(self.epochs),
            "patience": int(self.patience),
            "matched_hidden1": info.get("matched_hidden1"),
            "matched_hidden2": info.get("matched_hidden2"),
        }
        # Preserve historical window-random fingerprints while making the new
        # record-grouped protocol impossible to confuse with them.
        if self.split_strategy == "record_grouped":
            config["split_strategy"] = self.split_strategy
            config["group_unit"] = "raw_measurement_record"
        return config

    def config_fingerprint(self) -> str:
        raw = json.dumps(
            self.canonical_config(), sort_keys=True, separators=(",", ":"), ensure_ascii=True
        ).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:12]

    def tag(self) -> str:
        base = (
            f"{self.experiment_suite}__{self.method}_task{self.task}"
            f"_split{self.split_seed}_train{self.train_seed}"
        )
        if self.method in C.KAN_METHODS or self.kan_grid != C.KAN_GRID or self.kan_order != C.KAN_SPLINE_ORDER:
            if (
                self.kan_grid != C.KAN_GRID
                or self.kan_order != C.KAN_SPLINE_ORDER
                or self.kan_grid_head != C.KAN_GRID_HEAD
            ):
                base += f"_g{self.kan_grid}o{self.kan_order}h{self.kan_grid_head}"
        if self.method == "deep_coral" and self.coral_weight != C.CORAL_WEIGHT:
            base += f"_cw{self.coral_weight:g}"
        return f"{base}_cfg{self.config_fingerprint()}"

    def paths(self) -> tuple[Path, Path, Path]:
        root = suite_root(self.experiment_suite, self.protocol_version)
        tag = self.tag()
        ckpt = root / "checkpoints" / f"{tag}.pt"
        logj = root / "logs" / f"{tag}.json"
        csvp = root / "logs" / f"{tag}.csv"
        return ckpt, logj, csvp

    def expected_metadata(self) -> dict[str, Any]:
        info = self.matched_mlp_info()
        return {
            "method": self.method,
            "task": self.task,
            "dataset": self.dataset,
            "normalization": NORMALIZATION,
            "split_seed": int(self.split_seed),
            "train_seed": int(self.train_seed),
            "protocol_version": self.protocol_version,
            "experiment_suite": self.experiment_suite,
            "experiment_family": self.experiment_family,
            "split_strategy": self.split_strategy,
            "group_unit": "raw_measurement_record" if self.split_strategy == "record_grouped" else "window",
            "kan_grid": int(self.kan_grid),
            "kan_grid_head": int(self.kan_grid_head),
            "kan_order": int(self.kan_order),
            "coral_weight": float(self.coral_weight),
            "optimizer": "Adam",
            "learning_rate": float(self.lr),
            "weight_decay": float(self.weight_decay),
            "batch_size": int(self.batch_size),
            "maximum_epochs": int(self.epochs),
            "patience": int(self.patience),
            "matched_hidden1": info.get("matched_hidden1"),
            "matched_hidden2": info.get("matched_hidden2"),
            "config_fingerprint": self.config_fingerprint(),
        }


def metadata_matches(existing: dict, expected: RunConfig) -> bool:
    exp = expected.expected_metadata()
    for key, val in exp.items():
        if key not in existing:
            return False
        if isinstance(val, float):
            if abs(float(existing[key]) - val) > 1e-9:
                return False
        elif existing[key] != val:
            return False
    return True


def should_skip_run(existing_json: Path | None, cfg: RunConfig, ckpt: Path, force: bool) -> bool:
    if force:
        return False
    if not ckpt.exists() or existing_json is None or not existing_json.exists():
        return False
    from src.utils import load_json

    try:
        data = load_json(existing_json)
    except (OSError, ValueError):
        return False
    if data.get("completed") is not True or not metadata_matches(data, cfg):
        return False
    return checkpoint_is_valid(ckpt, cfg)


def _torch_load(path: Path):
    import torch

    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def checkpoint_is_valid(path: Path, cfg: RunConfig) -> bool:
    try:
        blob = _torch_load(path)
    except Exception:
        return False
    if not isinstance(blob, dict) or "state_dict" not in blob or "metrics" not in blob:
        return False
    expected = cfg.expected_metadata()
    keys = (
        "method", "task", "split_seed", "train_seed", "protocol_version",
        "experiment_suite", "config_fingerprint",
    )
    return all(blob.get(k) == expected.get(k) for k in keys)


def split_counts(num_classes: int = C.NUM_CLASSES) -> dict[str, int]:
    return {
        "n_src_train_per_class": C.N_SRC_TRAIN,
        "n_src_val_per_class": C.N_SRC_VAL,
        "n_tgt_labeled_per_class": C.N_TGT_LABELED,
        "n_tgt_unlabeled_per_class": C.N_TGT_UNLABELED,
        "n_tgt_test_per_class": C.N_TGT_TEST,
        "n_src_train_total": C.N_SRC_TRAIN * num_classes,
        "n_src_val_total": C.N_SRC_VAL * num_classes,
        "n_tgt_labeled_total": C.N_TGT_LABELED * num_classes,
        "n_tgt_unlabeled_total": C.N_TGT_UNLABELED * num_classes,
        "n_tgt_test_total": C.N_TGT_TEST * num_classes,
    }


def build_summary(
    cfg: RunConfig,
    best: dict,
    param_count: int,
    param_delta_vs_kan_dann: float | None,
    train_norm: dict,
    paths: dict[str, str],
    actual_counts: dict[str, Any],
) -> dict[str, Any]:
    metrics = best["metrics"]
    out = {
        **cfg.expected_metadata(),
        "seed": int(cfg.train_seed),  # backward-compatible alias
        "best_epoch": int(best["epoch"]),
        "source_val_acc": float(metrics["src_val_acc"]),
        "target_acc": float(metrics["tgt_test_acc"]),
        "target_precision": float(metrics["tgt_precision"]),
        "target_recall": float(metrics["tgt_recall"]),
        "target_f1": float(metrics["tgt_f1"]),
        "target_confusion": metrics.get("tgt_confusion"),
        "target_per_class_recall": metrics.get("tgt_per_class_recall"),
        "target_per_class_support": metrics.get("tgt_per_class_support"),
        "parameter_count": int(param_count),
        "param_delta_vs_kan_dann_pct": param_delta_vs_kan_dann,
        "split_counts": split_counts(),
        "actual_split_counts": actual_counts,
        "TRAIN_GLOBAL_MEAN": train_norm.get("TRAIN_GLOBAL_MEAN"),
        "TRAIN_GLOBAL_STD": train_norm.get("TRAIN_GLOBAL_STD"),
        **paths,
        "completed": True,
    }
    validate_run_metrics(out, require_checkpoint=False)
    return out


def validate_run_metrics(record: dict[str, Any], require_checkpoint: bool = True) -> None:
    required = (
        "method", "task", "dataset", "protocol_version", "experiment_suite",
        "experiment_family", "split_seed", "train_seed", "config_fingerprint",
        "best_epoch", "source_val_acc", "target_acc", "target_precision",
        "target_recall", "target_f1", "parameter_count", "actual_split_counts",
    )
    missing = [k for k in required if k not in record]
    if missing:
        raise ValueError(f"Run record missing required fields: {missing}")
    if record.get("completed") is not True:
        raise ValueError("Run record is not completed")
    cfg = RunConfig(
        method=record["method"],
        task=record["task"],
        dataset=record["dataset"],
        split_seed=int(record["split_seed"]),
        train_seed=int(record["train_seed"]),
        protocol_version=record["protocol_version"],
        experiment_suite=record["experiment_suite"],
        experiment_family=record["experiment_family"],
        kan_grid=int(record.get("kan_grid", C.KAN_GRID)),
        kan_grid_head=int(record.get("kan_grid_head", C.KAN_GRID_HEAD)),
        kan_order=int(record.get("kan_order", C.KAN_SPLINE_ORDER)),
        coral_weight=float(record.get("coral_weight", C.CORAL_WEIGHT)),
        epochs=int(record["maximum_epochs"]),
        lr=float(record["learning_rate"]),
        weight_decay=float(record["weight_decay"]),
        batch_size=int(record["batch_size"]),
        patience=int(record["patience"]),
        split_strategy=record.get("split_strategy", "window_random"),
    )
    if record["config_fingerprint"] != cfg.config_fingerprint():
        raise ValueError("Run record config_fingerprint does not match its metadata")
    if record.get("matched_hidden1") != cfg.expected_metadata().get("matched_hidden1"):
        raise ValueError("Run record matched_hidden1 does not match the configured model")
    if record.get("matched_hidden2") != cfg.expected_metadata().get("matched_hidden2"):
        raise ValueError("Run record matched_hidden2 does not match the configured model")
    max_epochs = int(record.get("maximum_epochs", 0))
    if not 1 <= int(record["best_epoch"]) <= max_epochs:
        raise ValueError(f"Invalid best_epoch={record['best_epoch']} for maximum_epochs={max_epochs}")
    for key in ("source_val_acc", "target_acc", "target_precision", "target_recall", "target_f1"):
        value = float(record[key])
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(f"Invalid {key}={value}")
    if int(record["parameter_count"]) <= 0:
        raise ValueError("parameter_count must be positive")
    actual = record["actual_split_counts"]
    expected = split_counts()
    count_pairs = {
        "actual_n_source_train": "n_src_train_total",
        "actual_n_source_val": "n_src_val_total",
        "actual_n_target_labeled": "n_tgt_labeled_total",
        "actual_n_target_unlabeled": "n_tgt_unlabeled_total",
        "actual_n_target_test": "n_tgt_test_total",
    }
    if cfg.split_strategy == "window_random":
        for actual_key, expected_key in count_pairs.items():
            if int(actual.get(actual_key, -1)) != int(expected[expected_key]):
                raise ValueError(
                    f"Split count mismatch for {actual_key}: "
                    f"actual={actual.get(actual_key)}, expected={expected[expected_key]}"
                )
    else:
        for actual_key in count_pairs:
            if int(actual.get(actual_key, 0)) <= 0:
                raise ValueError(f"Grouped split is empty: {actual_key}")
    if require_checkpoint and not Path(record.get("checkpoint", "")).exists():
        raise ValueError(f"Missing checkpoint: {record.get('checkpoint')}")
