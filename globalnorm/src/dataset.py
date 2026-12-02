"""PyTorch datasets for source / target (unsupervised DA; target labels held out)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config as C
from src.utils import ensure_dirs, save_json


def train_norm_path(task: str, split_seed: int, logs_dir: Path | None = None) -> Path:
    base = Path(logs_dir or C.LOGS)
    return base / f"train_norm_task{task}_split{split_seed}.json"


def compute_train_global_norm(
    X_source_train: np.ndarray,
    task: str,
    split_seed: int,
    logs_dir: Path | None = None,
) -> dict:
    """Global mean/std of source-train raw windows."""
    x = np.asarray(X_source_train, dtype=np.float64)
    stats = {
        "TRAIN_GLOBAL_MEAN": float(x.mean()),
        "TRAIN_GLOBAL_STD": float(x.std()) + 1e-8,
        "task": task,
        "split_seed": int(split_seed),
        "seed": int(split_seed),
        "n_train": int(len(x)),
        "shape": list(x.shape),
    }
    out_dir = Path(logs_dir or C.LOGS)
    ensure_dirs(out_dir)
    save_json(stats, train_norm_path(task, split_seed, out_dir))
    return stats


def load_train_global_norm(
    task: str,
    split_seed: int,
    processed_root: Path | None = None,
    logs_dir: Path | None = None,
) -> dict:
    path = train_norm_path(task, split_seed, logs_dir)
    if path.exists():
        from src.utils import load_json

        return load_json(path)
    processed_root = Path(processed_root or C.DATA_PROCESSED)
    src_name = C.TASKS[task]["source"]
    X_s, y_s = load_condition(processed_root, src_name)
    rng = np.random.default_rng(split_seed)
    s_tr, _ = _split_by_class(y_s, C.N_SRC_TRAIN, C.N_SRC_VAL, rng)
    return compute_train_global_norm(X_s[s_tr], task, split_seed, logs_dir)


def apply_train_global_norm(x: np.ndarray, mean: float, std: float) -> np.ndarray:
    return ((np.asarray(x, dtype=np.float64) - float(mean)) / float(std)).astype(np.float32)


def _per_sample_zscore(x: np.ndarray) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    std = x.std(axis=-1, keepdims=True) + 1e-8
    return ((x - mean) / std).astype(np.float32)


class ArrayDataset(Dataset):
    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        domain: int = 0,
        norm_mean: float | None = None,
        norm_std: float | None = None,
    ):
        if (norm_mean is None) != (norm_std is None):
            raise ValueError("norm_mean and norm_std must be provided together")
        normalized = (
            _per_sample_zscore(X)
            if norm_mean is None
            else apply_train_global_norm(X, norm_mean, norm_std)
        )
        self.X = torch.from_numpy(normalized)
        self.y = torch.from_numpy(y.astype(np.int64))
        self.domain = domain

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int):
        return self.X[i], self.y[i], self.domain


def _split_by_class(y: np.ndarray, n_train: int, n_val: int, rng: np.random.Generator):
    train_idx, val_idx = [], []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        required = n_train + n_val
        if len(idx) < required:
            raise ValueError(f"source class={int(c)}, actual={len(idx)}, required={required}")
        rng.shuffle(idx)
        train_idx.append(idx[:n_train])
        val_idx.append(idx[n_train : n_train + n_val])
    return np.concatenate(train_idx), np.concatenate(val_idx)


def _split_target(y: np.ndarray, rng: np.random.Generator):
    lab, unl, test = [], [], []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        required = C.N_TGT_LABELED + C.N_TGT_UNLABELED + C.N_TGT_TEST
        if len(idx) < required:
            raise ValueError(f"target class={int(c)}, actual={len(idx)}, required={required}")
        rng.shuffle(idx)
        lab.append(idx[: C.N_TGT_LABELED])
        test.append(idx[C.N_TGT_LABELED : C.N_TGT_LABELED + C.N_TGT_TEST])
        unl.append(
            idx[C.N_TGT_LABELED + C.N_TGT_TEST : C.N_TGT_LABELED + C.N_TGT_TEST + C.N_TGT_UNLABELED]
        )
    return np.concatenate(lab), np.concatenate(unl), np.concatenate(test)


def load_condition(processed_root: Path, condition: str):
    d = processed_root / condition
    X = np.load(d / "X.npy")
    y = np.load(d / "y.npy")
    return X, y


def load_record_ids(processed_root: Path, condition: str) -> np.ndarray:
    path = processed_root / condition / "record_id.npy"
    if not path.exists():
        raise FileNotFoundError(
            f"record-grouped splitting requires {path}. Re-run scripts/preprocess.py "
            "with the revised preprocessing code before training."
        )
    return np.load(path, allow_pickle=False).astype(str)


def _group_partition(
    y: np.ndarray,
    record_id: np.ndarray,
    fractions: tuple[float, ...],
    names: tuple[str, ...],
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    """Partition raw-record groups within each class; no record can cross subsets."""
    if len(y) != len(record_id):
        raise ValueError("record_id length does not match labels")
    parts: dict[str, list[np.ndarray]] = {name: [] for name in names}
    for c in np.unique(y):
        class_idx = np.where(y == c)[0]
        groups = np.unique(record_id[class_idx])
        if len(groups) < len(names):
            raise ValueError(
                f"class={int(c)} has {len(groups)} raw records, but {len(names)} "
                f"disjoint subsets are required: {names}"
            )
        groups = groups[rng.permutation(len(groups))]
        raw_counts = np.asarray(fractions, dtype=float) * len(groups)
        counts = np.maximum(1, np.floor(raw_counts).astype(int))
        while counts.sum() > len(groups):
            candidates = np.where(counts > 1)[0]
            counts[candidates[np.argmax(counts[candidates] - raw_counts[candidates])]] -= 1
        while counts.sum() < len(groups):
            counts[np.argmax(raw_counts - counts)] += 1
        start = 0
        for name, count in zip(names, counts.tolist()):
            selected = groups[start : start + count]
            parts[name].append(class_idx[np.isin(record_id[class_idx], selected)])
            start += count
    return {name: np.concatenate(chunks).astype(np.int64) for name, chunks in parts.items()}


def _record_group_audit(splits: dict, src_records: np.ndarray, tgt_records: np.ndarray) -> dict:
    mapping = {
        "source_train": ("source_train_idx", src_records),
        "source_val": ("source_val_idx", src_records),
        "target_labeled": ("target_labeled_idx", tgt_records),
        "target_unlabeled": ("target_unlabeled_idx", tgt_records),
        "target_test": ("target_test_idx", tgt_records),
    }
    groups = {
        name: set(records[np.asarray(splits[key], dtype=np.int64)].tolist())
        for name, (key, records) in mapping.items()
    }
    if groups["source_train"] & groups["source_val"]:
        raise ValueError("raw source records cross train/validation subsets")
    target_names = ("target_labeled", "target_unlabeled", "target_test")
    for i, left in enumerate(target_names):
        for right in target_names[i + 1 :]:
            if groups[left] & groups[right]:
                raise ValueError(f"raw target records cross subsets: {left}/{right}")
    return {
        "group_unit": "raw_measurement_record",
        "record_overlap_detected": False,
        "record_counts": {name: len(values) for name, values in groups.items()},
    }


def compute_split_indices(
    task: str,
    split_seed: int,
    processed_root: Path | None = None,
    split_strategy: str = "window_random",
) -> dict:
    """Return index arrays for a task/split_seed (shared by all methods)."""
    processed_root = Path(processed_root or C.DATA_PROCESSED)
    src_name = C.TASKS[task]["source"]
    tgt_name = C.TASKS[task]["target"]
    X_s, y_s = load_condition(processed_root, src_name)
    X_t, y_t = load_condition(processed_root, tgt_name)
    expected_classes = set(range(C.NUM_CLASSES))
    if set(map(int, np.unique(y_s))) != expected_classes:
        raise ValueError(f"source classes do not match expected {sorted(expected_classes)}")
    if set(map(int, np.unique(y_t))) != expected_classes:
        raise ValueError(f"target classes do not match expected {sorted(expected_classes)}")
    rng = np.random.default_rng(split_seed)
    if split_strategy == "record_grouped":
        src_records = load_record_ids(processed_root, src_name)
        tgt_records = load_record_ids(processed_root, tgt_name)
        source = _group_partition(y_s, src_records, (0.8, 0.2), ("train", "val"), rng)
        target = _group_partition(
            y_t, tgt_records, (0.1, 0.7, 0.2), ("labeled", "unlabeled", "test"), rng
        )
        s_tr, s_va = source["train"], source["val"]
        t_lab, t_unl, t_te = target["labeled"], target["unlabeled"], target["test"]
    elif split_strategy == "window_random":
        s_tr, s_va = _split_by_class(y_s, C.N_SRC_TRAIN, C.N_SRC_VAL, rng)
        t_lab, t_unl, t_te = _split_target(y_t, rng)
    else:
        raise ValueError(f"unknown split_strategy: {split_strategy}")
    splits = {
        "task": task,
        "split_seed": int(split_seed),
        "split_strategy": split_strategy,
        "source_train_idx": s_tr.tolist(),
        "source_val_idx": s_va.tolist(),
        "target_labeled_idx": t_lab.tolist(),
        "target_unlabeled_idx": t_unl.tolist(),
        "target_test_idx": t_te.tolist(),
    }
    _validate_split_indices(splits, y_s, y_t, require_fixed_counts=split_strategy == "window_random")
    splits["actual_counts"] = _actual_split_counts(splits, y_s, y_t)
    if split_strategy == "record_grouped":
        splits["split_audit"] = _record_group_audit(splits, src_records, tgt_records)
    return splits


def _validate_split_indices(
    splits: dict, y_s: np.ndarray, y_t: np.ndarray, require_fixed_counts: bool = True
) -> None:
    arrays = {
        key: np.asarray(splits[key], dtype=np.int64)
        for key in (
            "source_train_idx", "source_val_idx", "target_labeled_idx",
            "target_unlabeled_idx", "target_test_idx",
        )
    }
    for name, idx in arrays.items():
        if len(idx) != len(np.unique(idx)):
            raise ValueError(f"duplicate indices in {name}")
    if np.intersect1d(arrays["source_train_idx"], arrays["source_val_idx"]).size:
        raise ValueError("source train/validation overlap")
    target_names = ("target_labeled_idx", "target_unlabeled_idx", "target_test_idx")
    for i, left in enumerate(target_names):
        for right in target_names[i + 1 :]:
            if np.intersect1d(arrays[left], arrays[right]).size:
                raise ValueError(f"target splits overlap: {left} / {right}")
    expected = {
        "source_train_idx": C.N_SRC_TRAIN,
        "source_val_idx": C.N_SRC_VAL,
        "target_labeled_idx": C.N_TGT_LABELED,
        "target_unlabeled_idx": C.N_TGT_UNLABELED,
        "target_test_idx": C.N_TGT_TEST,
    }
    for name, per_class in expected.items():
        labels = y_s[arrays[name]] if name.startswith("source") else y_t[arrays[name]]
        counts = np.bincount(labels.astype(np.int64), minlength=C.NUM_CLASSES)
        if require_fixed_counts and not np.all(counts == per_class):
            raise ValueError(f"unexpected per-class counts in {name}: {counts.tolist()}")
        if not require_fixed_counts and not np.all(counts > 0):
            raise ValueError(f"empty class in grouped subset {name}: {counts.tolist()}")


def _actual_split_counts(splits: dict, y_s: np.ndarray, y_t: np.ndarray) -> dict:
    mapping = {
        "source_train": ("source_train_idx", y_s),
        "source_val": ("source_val_idx", y_s),
        "target_labeled": ("target_labeled_idx", y_t),
        "target_unlabeled": ("target_unlabeled_idx", y_t),
        "target_test": ("target_test_idx", y_t),
    }
    totals, per_class = {}, {}
    for name, (key, labels_all) in mapping.items():
        idx = np.asarray(splits[key], dtype=np.int64)
        counts = np.bincount(labels_all[idx].astype(np.int64), minlength=C.NUM_CLASSES)
        totals[f"actual_n_{name}"] = int(len(idx))
        per_class[name] = {str(i): int(v) for i, v in enumerate(counts.tolist())}
    return {**totals, "actual_per_class_counts": per_class}


@dataclass
class DALoaders:
    source_train: DataLoader
    source_val: DataLoader
    target_labeled: DataLoader  # held-out; not used by train.py in unsupervised mode
    target_unlabeled: DataLoader
    target_test: DataLoader
    n_classes: int
    task: str
    source: str
    target: str
    split_seed: int = C.SEED
    train_seed: int = C.SEED
    split_indices: dict = field(default_factory=dict)


def load_target_test_raw(
    task: str,
    split_seed: int = C.SEED,
    seed: int | None = None,
    processed_root: Path | None = None,
    split_strategy: str = "window_random",
):
    """Raw target-test windows (before normalization), same split as training."""
    split_seed = split_seed if seed is None else seed
    if task not in C.TASKS:
        raise ValueError(f"Unknown task {task}, choose from {list(C.TASKS)}")
    processed_root = Path(processed_root or C.DATA_PROCESSED)
    tgt_name = C.TASKS[task]["target"]
    X_t, y_t = load_condition(processed_root, tgt_name)
    indices = compute_split_indices(task, split_seed, processed_root, split_strategy=split_strategy)
    t_te = np.array(indices["target_test_idx"], dtype=np.int64)
    return X_t[t_te], y_t[t_te]


def build_dataloaders(
    task: str,
    split_seed: int = C.SEED,
    train_seed: int | None = None,
    seed: int | None = None,
    processed_root: Path | None = None,
    logs_dir: Path | None = None,
    batch_size: int | None = None,
    split_strategy: str = "window_random",
) -> DALoaders:
    """Build loaders. split_seed controls indices; train_seed controls shuffle/init."""
    if seed is not None:
        split_seed = seed
        train_seed = seed if train_seed is None else train_seed
    train_seed = split_seed if train_seed is None else train_seed

    if task not in C.TASKS:
        raise ValueError(f"Unknown task {task}, choose from {list(C.TASKS)}")
    processed_root = Path(processed_root or C.DATA_PROCESSED)
    batch_size = batch_size or C.BATCH_SIZE
    src_name = C.TASKS[task]["source"]
    tgt_name = C.TASKS[task]["target"]

    X_s, y_s = load_condition(processed_root, src_name)
    X_t, y_t = load_condition(processed_root, tgt_name)

    split_indices = compute_split_indices(
        task, split_seed, processed_root, split_strategy=split_strategy
    )
    s_tr = np.array(split_indices["source_train_idx"], dtype=np.int64)
    s_va = np.array(split_indices["source_val_idx"], dtype=np.int64)
    t_lab = np.array(split_indices["target_labeled_idx"], dtype=np.int64)
    t_unl = np.array(split_indices["target_unlabeled_idx"], dtype=np.int64)
    t_te = np.array(split_indices["target_test_idx"], dtype=np.int64)

    train_norm = compute_train_global_norm(X_s[s_tr], task, split_seed, logs_dir)
    norm_mean = float(train_norm["TRAIN_GLOBAL_MEAN"])
    norm_std = float(train_norm["TRAIN_GLOBAL_STD"])

    def loader(X, y, domain, shuffle, gen_offset: int):
        ds = ArrayDataset(
            X,
            y,
            domain=domain,
            norm_mean=norm_mean,
            norm_std=norm_std,
        )
        kwargs = dict(
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=C.NUM_WORKERS,
            drop_last=shuffle,
            pin_memory=torch.cuda.is_available(),
        )
        if shuffle:
            g = torch.Generator()
            g.manual_seed(int(train_seed) + gen_offset)
            kwargs["generator"] = g
        return DataLoader(ds, **kwargs)

    return DALoaders(
        source_train=loader(X_s[s_tr], y_s[s_tr], 0, True, 0),
        source_val=loader(X_s[s_va], y_s[s_va], 0, False, 1),
        target_labeled=loader(X_t[t_lab], y_t[t_lab], 1, True, 2),
        target_unlabeled=loader(X_t[t_unl], y_t[t_unl], 1, True, 3),
        target_test=loader(X_t[t_te], y_t[t_te], 1, False, 4),
        n_classes=C.NUM_CLASSES,
        task=task,
        source=src_name,
        target=tgt_name,
        split_seed=int(split_seed),
        train_seed=int(train_seed),
        split_indices=split_indices,
    )
