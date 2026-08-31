"""CWRU 12 kHz drive-end cross-load transfer (Task 1).

Does NOT modify Paderborn paths. Data lives under data/cwru/,
checkpoints under results/cwru/.

10-class split (mainstream CWRU literature, e.g. Zhang et al. / Smith & Randall):
  0 Normal
  1–3 Inner race  0.007 / 0.014 / 0.021 in
  4–6 Ball        0.007 / 0.014 / 0.021 in
  7–9 Outer race  0.007 / 0.014 / 0.021 in at 6 o'clock (centered).
3 o'clock and 12 o'clock OR files are excluded so every severity has one OR class.

Protocol copied from Paderborn (config.py / dataset.py / train.py):
  window=2048, hop=1024, per-sample z-score, Adam 1e-3, wd=1e-4,
  batch=64, up to 100 epochs with early stopping (patience=15),
  DANN λ schedule, unsupervised target (700 unlabeled; 100 labeled held out).
Unlike Paderborn (windows mixed then split), each CWRU recording is split on
the time axis first so overlapping windows cannot leak across train/val/test.
"""

from __future__ import annotations

import csv
import json
import urllib.request
from pathlib import Path

import numpy as np
import torch
from scipy.io import loadmat
from torch.utils.data import DataLoader

import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config as C
from src.dataset import ArrayDataset, DALoaders
from src.models import build_model
from src.preprocess import slice_windows
from src.train import train_dann, train_source_only
from src.utils import ensure_dirs, get_device, save_json, set_seed

# Isolated from Paderborn config — do not write into data/raw or results/checkpoints.
CWRU_RAW = C.REPO_ROOT / "data" / "cwru" / "raw"
CWRU_PROCESSED = C.REPO_ROOT / "data" / "cwru" / "processed"
CWRU_CHECKPOINTS = C.RESULTS / "cwru" / "checkpoints"
CWRU_LOGS = C.RESULTS / "cwru" / "logs"
CWRU_CSV = C.RESULTS / "cwru_cross_load.csv"

CWRU_SEEDS = [42, 123, 456, 7, 2024, 3407, 8888, 31415]
CWRU_METHODS = ["source_kan", "dann_fc", "cdan_concat", "cdan_multilinear", "kan_dann", "deep_coral"]
CWRU_NUM_CLASSES = 10

# Official 12 kHz DE file IDs: columns = load 0/1/2/3 hp.
# Source: https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data
# Normal: https://engineering.case.edu/bearingdatacenter/normal-baseline-data
CWRU_FILES = {
    0: {"name": "Normal", "ids": [97, 98, 99, 100]},
    1: {"name": "IR007", "ids": [105, 106, 107, 108]},
    2: {"name": "IR014", "ids": [169, 170, 171, 172]},
    3: {"name": "IR021", "ids": [209, 210, 211, 212]},
    4: {"name": "B007", "ids": [118, 119, 120, 121]},
    5: {"name": "B014", "ids": [185, 186, 187, 188]},
    6: {"name": "B021", "ids": [222, 223, 224, 225]},
    7: {"name": "OR007@6", "ids": [130, 131, 132, 133]},
    8: {"name": "OR014@6", "ids": [197, 198, 199, 200]},
    9: {"name": "OR021@6", "ids": [234, 235, 236, 237]},
}

CWRU_LOADS = (0, 1, 2, 3)
CWRU_TASKS = {
    "L0": {"source": 0, "target": 1, "shift": "load 0hp -> 1hp"},
    "L1": {"source": 1, "target": 2, "shift": "load 1hp -> 2hp"},
    "L2": {"source": 2, "target": 3, "shift": "load 2hp -> 3hp"},
}

CLASS_NAMES = [CWRU_FILES[i]["name"] for i in range(CWRU_NUM_CLASSES)]

_URLS = (
    "https://engineering.case.edu/sites/default/files/{id}.mat",
    "http://csegroups.case.edu/sites/default/files/bearingdatacenter/files/Datafiles/{id}.mat",
)


def _file_id(cls: int, load: int) -> int:
    return int(CWRU_FILES[cls]["ids"][load])


def mat_path(cls: int, load: int) -> Path:
    return CWRU_RAW / f"{_file_id(cls, load)}.mat"


def download_cwru(raw_root: Path | None = None) -> list[Path]:
    raw_root = Path(raw_root or CWRU_RAW)
    raw_root.mkdir(parents=True, exist_ok=True)
    missing = []
    ua = {"User-Agent": "Mozilla/5.0 (compatible; KAN-DANN-repro/1.0)"}
    ids = sorted({fid for spec in CWRU_FILES.values() for fid in spec["ids"]})
    for fid in ids:
        dest = raw_root / f"{fid}.mat"
        if dest.exists() and dest.stat().st_size > 1000:
            print(f"  have {dest.name}", flush=True)
            continue
        ok = False
        for tmpl in _URLS:
            url = tmpl.format(id=fid)
            try:
                req = urllib.request.Request(url, headers=ua)
                with urllib.request.urlopen(req, timeout=60) as resp:
                    data = resp.read()
                if len(data) < 1000 or data[:15].lower().startswith(b"<!doctype"):
                    continue
                dest.write_bytes(data)
                print(f"  downloaded {dest.name}  {len(data)} bytes", flush=True)
                ok = True
                break
            except Exception as e:
                print(f"  fail {url}: {e}", flush=True)
        if not ok:
            missing.append(dest)
    return missing


def load_de_time(path: Path) -> np.ndarray:
    mat = loadmat(path, squeeze_me=True, struct_as_record=False)
    keys = [k for k in mat if not k.startswith("__") and str(k).endswith("DE_time")]
    if not keys:
        keys = [k for k in mat if "DE_time" in str(k)]
    if not keys:
        raise RuntimeError(f"no DE_time in {path}: {list(mat)}")
    sig = np.asarray(mat[keys[0]], dtype=np.float64).reshape(-1)
    if sig.size < C.WINDOW:
        raise RuntimeError(f"{path} DE_time too short: {sig.size}")
    return sig


def _contiguous_cuts(n: int, fractions: tuple[float, ...], gap: int) -> list[tuple[int, int]]:
    n_gap = max(len(fractions) - 1, 0)
    usable = n - n_gap * gap
    if usable < C.WINDOW * len(fractions):
        gap = 0
        usable = n
    lengths = [int(usable * f) for f in fractions]
    lengths[-1] = usable - sum(lengths[:-1])
    out, pos = [], 0
    for i, length in enumerate(lengths):
        out.append((pos, pos + max(length, 0)))
        pos = pos + length + (gap if i < n_gap else 0)
    return out


def _windows_in(sig: np.ndarray, start: int, end: int) -> np.ndarray:
    return slice_windows(sig[start:end], C.WINDOW, C.HOP)


def _fit_count(x: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Match Paderborn per-class counts; replacement only inside this time split."""
    if len(x) == 0:
        return x
    if len(x) >= n:
        return x[rng.choice(len(x), size=n, replace=False)]
    extra = rng.choice(len(x), size=n - len(x), replace=True)
    return np.concatenate([x, x[extra]], axis=0)


def _stack_xy(windows: list[np.ndarray], labels: list[int]) -> tuple[np.ndarray, np.ndarray]:
    xs = [w[:, None, :] if w.ndim == 2 else w for w in windows]
    X = np.concatenate(xs, axis=0).astype(np.float32)
    y = np.concatenate(
        [np.full(len(w), lab, dtype=np.int64) for w, lab in zip(windows, labels)],
        axis=0,
    )
    return X, y


def preprocess_load(load: int, seed: int = C.SEED) -> dict:
    """Window one load (domain) into X.npy / y.npy plus time-split index files."""
    rng = np.random.default_rng(seed)
    out = CWRU_PROCESSED / f"hp{load}"
    out.mkdir(parents=True, exist_ok=True)
    xs, ys = [], []
    report = {"load_hp": load, "classes": {}}
    for cls in range(CWRU_NUM_CLASSES):
        path = mat_path(cls, load)
        if not path.exists():
            raise FileNotFoundError(f"missing {path}")
        sig = load_de_time(path)
        windows = slice_windows(sig, C.WINDOW, C.HOP)
        sampled = _fit_count(windows, C.SAMPLES_PER_CLASS, rng)
        xs.append(sampled[:, None, :])
        ys.append(np.full(len(sampled), cls, dtype=np.int64))
        report["classes"][CLASS_NAMES[cls]] = {
            "file": path.name,
            "n_raw": int(len(sig)),
            "n_windows": int(len(windows)),
            "n_kept": int(len(sampled)),
        }
        np.save(out / f"sig_cls{cls}.npy", sig.astype(np.float32))
    X = np.concatenate(xs, axis=0)
    y = np.concatenate(ys, axis=0)
    perm = rng.permutation(len(X))
    np.save(out / "X.npy", X[perm])
    np.save(out / "y.npy", y[perm])
    report["n_total"] = int(len(X))
    report["X_shape"] = list(X.shape)
    save_json(report, out / "meta.json")
    print(f"  hp{load}: X={tuple(X.shape)}", flush=True)
    return report


def preprocess_all_cwru(seed: int = C.SEED) -> dict:
    summary = {}
    for load in CWRU_LOADS:
        print(f"\n=== CWRU preprocess load {load} hp ===", flush=True)
        summary[str(load)] = preprocess_load(load, seed=seed)
    save_json(summary, CWRU_PROCESSED / "meta.json")
    return summary


def _split_recording(sig: np.ndarray, fractions: tuple[float, ...], rng: np.random.Generator, counts: tuple[int, ...]):
    cuts = _contiguous_cuts(len(sig), fractions, gap=C.WINDOW)
    parts = []
    for (a, b), n in zip(cuts, counts):
        w = _windows_in(sig, a, b)
        parts.append(_fit_count(w, n, rng)[:, None, :] if len(w) else np.empty((0, 1, C.WINDOW), np.float32))
    return parts


def build_cwru_dataloaders(task: str, seed: int) -> DALoaders:
    if task not in CWRU_TASKS:
        raise ValueError(f"Unknown CWRU task {task}, choose from {list(CWRU_TASKS)}")
    spec = CWRU_TASKS[task]
    src_hp, tgt_hp = spec["source"], spec["target"]
    rng = np.random.default_rng(seed)

    src_parts = {k: [] for k in ("tr", "va")}
    tgt_parts = {k: [] for k in ("lab", "unl", "te")}
    src_y = {k: [] for k in src_parts}
    tgt_y = {k: [] for k in tgt_parts}

    for cls in range(CWRU_NUM_CLASSES):
        sig_s = load_de_time(mat_path(cls, src_hp))
        sig_t = load_de_time(mat_path(cls, tgt_hp))
        s_tr, s_va = _split_recording(
            sig_s, (0.8, 0.2), rng, (C.N_SRC_TRAIN, C.N_SRC_VAL)
        )
        t_lab, t_unl, t_te = _split_recording(
            sig_t,
            (0.10, 0.70, 0.20),
            rng,
            (C.N_TGT_LABELED, C.N_TGT_UNLABELED, C.N_TGT_TEST),
        )
        src_parts["tr"].append(s_tr)
        src_parts["va"].append(s_va)
        tgt_parts["lab"].append(t_lab)
        tgt_parts["unl"].append(t_unl)
        tgt_parts["te"].append(t_te)
        src_y["tr"].append(cls)
        src_y["va"].append(cls)
        tgt_y["lab"].append(cls)
        tgt_y["unl"].append(cls)
        tgt_y["te"].append(cls)

    def pack(parts, labels):
        return _stack_xy(parts, labels)

    X_tr, y_tr = pack(src_parts["tr"], src_y["tr"])
    X_va, y_va = pack(src_parts["va"], src_y["va"])
    X_lab, y_lab = pack(tgt_parts["lab"], tgt_y["lab"])
    X_unl, y_unl = pack(tgt_parts["unl"], tgt_y["unl"])
    X_te, y_te = pack(tgt_parts["te"], tgt_y["te"])

    def loader(X, y, domain, shuffle):
        return DataLoader(
            ArrayDataset(X, y, domain=domain),
            batch_size=C.BATCH_SIZE,
            shuffle=shuffle,
            num_workers=C.NUM_WORKERS,
            drop_last=shuffle,
            pin_memory=torch.cuda.is_available(),
        )

    return DALoaders(
        source_train=loader(X_tr, y_tr, 0, True),
        source_val=loader(X_va, y_va, 0, False),
        target_labeled=loader(X_lab, y_lab, 1, True),
        target_unlabeled=loader(X_unl, y_unl, 1, True),
        target_test=loader(X_te, y_te, 1, False),
        n_classes=CWRU_NUM_CLASSES,
        task=task,
        source=f"{src_hp}hp",
        target=f"{tgt_hp}hp",
    )


def raw_ready() -> bool:
    return all(mat_path(cls, load).exists() for cls in range(CWRU_NUM_CLASSES) for load in CWRU_LOADS)


def run_cwru_train(method: str, task: str, seed: int, epochs: int | None = None, lr: float | None = None) -> dict:
    epochs = epochs or C.EPOCHS
    lr = lr or C.LR
    set_seed(seed)
    device = get_device()
    loaders = build_cwru_dataloaders(task, seed)
    model = build_model(
        method,
        loaders.n_classes,
        kan_grid=C.KAN_GRID,
        kan_grid_head=C.KAN_GRID_HEAD,
        kan_order=C.KAN_SPLINE_ORDER,
    ).to(device)

    tag = f"{method}_task{task}_seed{seed}"
    ensure_dirs(CWRU_CHECKPOINTS, CWRU_LOGS)
    csv_path = CWRU_LOGS / f"{tag}.csv"
    fields = ["epoch", "loss", "alpha", "src_val_acc"]
    csv_file = open(csv_path, "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(csv_file, fieldnames=fields)
    writer.writeheader()

    def log_cb(row):
        writer.writerow({k: row[k] for k in fields})
        csv_file.flush()

    print(
        f"\n=== CWRU {method} | Task {task} ({CWRU_TASKS[task]['shift']}) "
        f"| seed={seed} | device={device} ===",
        flush=True,
    )
    if method in ("source_cnn", "source_kan"):
        _, best = train_source_only(model, loaders, device, epochs, lr, log_cb)
    else:
        _, best = train_dann(model, loaders, device, epochs, lr, log_cb)
    csv_file.close()

    ckpt = CWRU_CHECKPOINTS / f"{tag}.pt"
    torch.save(
        {
            "state_dict": best["state"],
            "metrics": best["metrics"],
            "method": method,
            "task": task,
            "seed": seed,
            "dataset": "cwru",
        },
        ckpt,
    )
    summary = {
        "method": method,
        "task": task,
        "seed": seed,
        "best_epoch": best["epoch"],
        "accuracy": best["metrics"]["tgt_test_acc"],
        "macro_f1": best["metrics"]["tgt_f1"],
        "target_acc": best["metrics"]["tgt_test_acc"],
        "target_f1": best["metrics"]["tgt_f1"],
        "target_precision": best["metrics"]["tgt_precision"],
        "target_recall": best["metrics"]["tgt_recall"],
        "source_val_acc": best["metrics"]["src_val_acc"],
        "checkpoint": str(ckpt),
        "log": str(csv_path),
    }
    save_json(summary, CWRU_LOGS / f"{tag}.json")
    print(
        f"Best src_val={summary['source_val_acc']:.4f} @ epoch {summary['best_epoch']}  "
        f"tgt_test={summary['accuracy']:.4f}  -> {ckpt}",
        flush=True,
    )
    return summary


def _write_csv(rows: list[dict], path: Path) -> None:
    fields = [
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
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in fields})


def _print_summary(rows: list[dict]) -> None:
    from collections import defaultdict

    groups = defaultdict(list)
    for r in rows:
        groups[(r["method"], r["task"])].append(r)
    print("\n===== CWRU cross-load  mean ± std (target acc / macro-F1) =====", flush=True)
    print(f"{'method':12s} {'task':4s} {'n':>3s}  acc                    f1", flush=True)
    for (method, task), rs in sorted(groups.items()):
        acc = np.array([float(x["accuracy"]) for x in rs], dtype=np.float64)
        f1 = np.array([float(x["macro_f1"]) for x in rs], dtype=np.float64)
        ddof = 1 if len(rs) > 1 else 0
        print(
            f"{method:12s} {task:4s} {len(rs):3d}  "
            f"{acc.mean() * 100:6.2f} ± {acc.std(ddof=ddof) * 100:.2f}   "
            f"{f1.mean() * 100:6.2f} ± {f1.std(ddof=ddof) * 100:.2f}",
            flush=True,
        )


def run_cwru_suite(
    methods: list[str] | None = None,
    tasks: list[str] | None = None,
    seeds: list[int] | None = None,
    skip_existing: bool = True,
) -> list[dict]:
    methods = methods or list(CWRU_METHODS)
    tasks = tasks or list(CWRU_TASKS)
    seeds = seeds or list(CWRU_SEEDS)
    rows = []
    total = len(methods) * len(tasks) * len(seeds)
    k = 0
    for seed in seeds:
        for task in tasks:
            for method in methods:
                k += 1
                tag = f"{method}_task{task}_seed{seed}"
                logj = CWRU_LOGS / f"{tag}.json"
                ckpt = CWRU_CHECKPOINTS / f"{tag}.pt"
                if skip_existing and logj.exists() and ckpt.exists():
                    with open(logj, encoding="utf-8") as f:
                        rows.append(json.load(f))
                    print(f"[{k}/{total}] skip {tag}", flush=True)
                    continue
                print(f"[{k}/{total}] train {tag}", flush=True)
                rows.append(run_cwru_train(method, task, seed))
    _write_csv(rows, CWRU_CSV)
    _print_summary(rows)
    print(f"Wrote {CWRU_CSV}", flush=True)
    return rows
