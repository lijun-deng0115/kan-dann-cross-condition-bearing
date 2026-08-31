"""Revision extras: multi-seed aggregation, CDAN-ready logs, complexity, noise robustness."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score

import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config as C
from src.dataset import apply_train_global_norm, load_target_test_raw
from src.models import build_model
from src.protocol import PROTOCOL_VERSION, RunConfig, protocol_figures, protocol_logs, suite_root
from src.utils import get_device, load_json, save_json, set_seed

NOISE_PROTOCOL = "awgn_on_source_train_globalnorm_input"
STD_WARN = 0.015


def aggregate_runs(rows: list[dict]) -> list[dict]:
    """Collapse per-seed logs into mean ± std rows for the paper JSON."""
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        groups[(r["method"], r["task"])].append(r)

    out = []
    for (method, task), rs in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        rs = sorted(rs, key=lambda x: int(x.get("train_seed", x.get("seed", 0))))
        acc = np.array([float(x["target_acc"]) for x in rs], dtype=np.float64)
        f1 = np.array([float(x["target_f1"]) for x in rs], dtype=np.float64)
        prec = np.array([float(x["target_precision"]) for x in rs], dtype=np.float64)
        rec = np.array([float(x["target_recall"]) for x in rs], dtype=np.float64)
        src = np.array([float(x["source_val_acc"]) for x in rs], dtype=np.float64)
        n = len(rs)
        ddof = 1 if n > 1 else 0
        row = {
            "method": method,
            "task": task,
            "mean_target_acc": float(acc.mean()),
            "std_target_acc": float(acc.std(ddof=ddof)),
            "mean_target_f1": float(f1.mean()),
            "std_target_f1": float(f1.std(ddof=ddof)),
            "mean_target_precision": float(prec.mean()),
            "std_target_precision": float(prec.std(ddof=ddof)),
            "mean_target_recall": float(rec.mean()),
            "std_target_recall": float(rec.std(ddof=ddof)),
            "mean_source_val_acc": float(src.mean()),
            "std_source_val_acc": float(src.std(ddof=ddof)),
            "target_acc": float(acc.mean()),
            "target_f1": float(f1.mean()),
            "target_precision": float(prec.mean()),
            "target_recall": float(rec.mean()),
            "source_val_acc": float(src.mean()),
            "best_epoch": int(np.round(np.mean([int(x["best_epoch"]) for x in rs]))),
            "n_seeds": n,
            "seeds": [int(x.get("train_seed", x.get("seed", 0))) for x in rs],
            "per_seed": [
                {
                    "seed": int(x.get("train_seed", x.get("seed", 0))),
                    "train_seed": int(x.get("train_seed", x.get("seed", 0))),
                    "target_acc": float(x["target_acc"]),
                    "target_f1": float(x["target_f1"]),
                    "target_precision": float(x["target_precision"]),
                    "target_recall": float(x["target_recall"]),
                    "best_epoch": int(x["best_epoch"]),
                }
                for x in rs
            ],
        }
        out.append(row)
    return out


def warn_high_std(agg: list[dict], thresh: float = STD_WARN) -> list[dict]:
    flagged = []
    for r in agg:
        if r["n_seeds"] >= 2 and r["std_target_acc"] > thresh:
            flagged.append(r)
            print(
                f"WARNING: {r['method']} Task {r['task']} "
                f"std={r['std_target_acc'] * 100:.2f}% > {thresh * 100:.1f}%. "
                f"Consider adding seed 789.",
                flush=True,
            )
    return flagged


def save_multi_seed(rows: list[dict], path: Path | None = None) -> list[dict]:
    agg = aggregate_runs(rows)
    warn_high_std(agg)
    path = Path(path or protocol_logs(PROTOCOL_VERSION, "main_multisplit") / "ablation_summary_multi_seed.json")
    save_json(agg, path)
    print("\n===== Multi-seed mean ± std (target acc) =====", flush=True)
    print(f"{'method':16s} {'task':4s} {'n':>3s}  acc                    f1", flush=True)
    for r in agg:
        print(
            f"{r['method']:16s} {r['task']:4s} {r['n_seeds']:3d}  "
            f"{r['mean_target_acc'] * 100:6.2f} ± {r['std_target_acc'] * 100:.2f}   "
            f"{r['mean_target_f1'] * 100:6.2f} ± {r['std_target_f1'] * 100:.2f}",
            flush=True,
        )
    print(f"Wrote {path}", flush=True)
    return agg


def add_awgn_zscore(x_z: np.ndarray, snr_db: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Add AWGN in the training input space (per-sample z-score, std ≈ 1).

    SNR = 20 log10(1 / noise_std). Do not z-score again after adding noise.
    """
    x_z = np.asarray(x_z, dtype=np.float32)
    noise_std = 10.0 ** (-float(snr_db) / 20.0)
    noise = rng.standard_normal(size=x_z.shape).astype(np.float32) * np.float32(noise_std)
    return x_z + noise, noise


def empirical_snr_db_z(x_z: np.ndarray, noise: np.ndarray) -> float:
    sp = float(np.mean(np.asarray(x_z, dtype=np.float64) ** 2))
    npow = float(np.mean(np.asarray(noise, dtype=np.float64) ** 2))
    if npow <= 0:
        return float("inf")
    return float(10.0 * np.log10(max(sp, 1e-12) / npow))


@torch.no_grad()
def accuracy_arrays(model, X: np.ndarray, y: np.ndarray, device, batch_size: int | None = None) -> float:
    model.eval()
    batch_size = batch_size or C.BATCH_SIZE
    xt = torch.from_numpy(np.asarray(X, dtype=np.float32))
    yt = np.asarray(y, dtype=np.int64)
    preds = []
    for i in range(0, len(xt), batch_size):
        xb = xt[i : i + batch_size].to(device)
        logits, _, _ = model(xb, alpha=0.0)
        preds.append(logits.argmax(dim=1).cpu().numpy())
    y_pred = np.concatenate(preds)
    return float(accuracy_score(yt, y_pred))


def load_checkpoint(method: str, task: str, seed: int, device: torch.device):
    cfg = RunConfig(
        method=method,
        task=task,
        split_seed=seed,
        train_seed=seed,
        experiment_suite="main_multisplit",
        experiment_family="multi_split",
    )
    ckpt = cfg.paths()[0]
    if not ckpt.exists():
        raise FileNotFoundError(f"Missing checkpoint {ckpt}")
    model = build_model(
        method,
        C.NUM_CLASSES,
        kan_grid=C.KAN_GRID,
        kan_grid_head=C.KAN_GRID_HEAD,
        kan_order=C.KAN_SPLINE_ORDER,
    ).to(device)
    try:
        blob = torch.load(ckpt, map_location=device, weights_only=False)
    except TypeError:
        blob = torch.load(ckpt, map_location=device)
    incompat = model.load_state_dict(blob["state_dict"], strict=True)
    model.eval()
    ckpt_acc = None
    if isinstance(blob.get("metrics"), dict):
        ckpt_acc = blob["metrics"].get("tgt_test_acc")
    print(
        f"      checkpoint {ckpt.name}  "
        f"ckpt_tgt_acc={None if ckpt_acc is None else f'{float(ckpt_acc) * 100:.2f}%'}  "
        f"missing={len(incompat.missing_keys)} unexpected={len(incompat.unexpected_keys)}",
        flush=True,
    )
    norm = blob.get("train_norm")
    if not isinstance(norm, dict) or not {"TRAIN_GLOBAL_MEAN", "TRAIN_GLOBAL_STD"} <= norm.keys():
        raise ValueError(f"Checkpoint {ckpt} has no source-train global normalization metadata")
    return model, ckpt_acc, norm


def _log_noise_diagnostics(x_z: np.ndarray, snr_db: float, rng: np.random.Generator) -> None:
    x0 = np.asarray(x_z[:1], dtype=np.float32)
    noisy, noise = add_awgn_zscore(x0, snr_db, rng)
    print(f"      === SNR target = {snr_db:+.0f} dB ===", flush=True)
    print(f"      z-scored range: [{x0.min():.3f}, {x0.max():.3f}]  std={x0.std():.3f}", flush=True)
    print(f"      Noise std: {noise.std():.4f}  (target {10 ** (-snr_db / 20.0):.4f})", flush=True)
    print(f"      Actual SNR: {empirical_snr_db_z(x0, noise):.2f} dB", flush=True)
    print(f"      Noisy range: [{noisy.min():.3f}, {noisy.max():.3f}]  std={noisy.std():.3f}", flush=True)


def noise_json_is_broken(path: Path | None = None) -> bool:
    path = Path(path or protocol_logs(PROTOCOL_VERSION, "main_multisplit") / "noise_robustness.json")
    if not path.exists():
        return True
    payload = load_json(path)
    if payload.get("protocol") != NOISE_PROTOCOL:
        return True
    accs = []
    cleans = []
    for rec in payload.get("methods", {}).values():
        accs.extend(rec.get("mean") or [])
        if rec.get("mean_clean") is not None:
            cleans.append(float(rec["mean_clean"]))
    if not accs:
        return True
    if cleans and float(min(cleans)) < 0.80:
        return True
    return float(max(accs)) < 0.80


def run_noise(
    task: str = "A",
    methods: list[str] | None = None,
    seeds: list[int] | None = None,
    snr_levels: list[int] | None = None,
) -> dict:
    methods = methods or list(C.NOISE_METHODS)
    seeds = seeds or list(C.SEEDS)
    snr_levels = snr_levels or list(C.SNR_LEVELS)
    device = get_device()

    available = []
    for method in methods:
        for seed in seeds:
            ckpt = RunConfig(
                method=method, task=task, split_seed=seed, train_seed=seed,
                experiment_suite="main_multisplit", experiment_family="multi_split",
            ).paths()[0]
            if ckpt.exists():
                available.append((method, seed))
            else:
                print(f"skip noise {method} Task {task} seed {seed}: no checkpoint", flush=True)
    if not available:
        raise FileNotFoundError("No checkpoints for noise evaluation. Train first.")

    results = {
        m: {"snr": list(snr_levels), "mean": [], "std": [], "clean": [], "per_seed": {}}
        for m in methods
    }

    print(f"\n===== Noise robustness  Task {task}  device={device} =====", flush=True)
    print(
        "      protocol: source-train global z-score -> AWGN in normalized input space",
        flush=True,
    )
    print(f"      SNR levels (dB): {snr_levels}", flush=True)
    for method in methods:
        method_seeds = [s for m, s in available if m == method]
        if not method_seeds:
            continue
        per_seed = {s: [] for s in method_seeds}
        clean_seed = {}
        for seed in method_seeds:
            set_seed(seed)
            X_raw, y_te = load_target_test_raw(task, seed=seed)
            model, ckpt_acc, norm = load_checkpoint(method, task, seed, device)
            assert not model.training, "model must be in eval mode"

            X_norm = apply_train_global_norm(
                X_raw, norm["TRAIN_GLOBAL_MEAN"], norm["TRAIN_GLOBAL_STD"]
            )
            acc_clean = accuracy_arrays(model, X_norm, y_te, device)
            clean_seed[seed] = acc_clean
            print(
                f"  {method:12s} seed={seed}  CLEAN (no noise)  acc={acc_clean * 100:.2f}%  "
                f"eval={not model.training}  X={tuple(X_raw.shape)}",
                flush=True,
            )
            if ckpt_acc is not None and abs(float(ckpt_acc) - acc_clean) > 0.05:
                print(
                    f"      WARNING: CLEAN {acc_clean * 100:.2f}% differs from "
                    f"checkpoint tgt_test_acc {float(ckpt_acc) * 100:.2f}%.",
                    flush=True,
                )
            if acc_clean < 0.8:
                print("      ERROR: CLEAN acc < 80%. Weights or test split are wrong.", flush=True)

            _log_noise_diagnostics(X_norm, int(snr_levels[0]), np.random.default_rng(seed + 1))
            _log_noise_diagnostics(X_norm, int(snr_levels[-1]), np.random.default_rng(seed + 2))

            rng = np.random.default_rng(seed + 10007)
            accs = []
            for snr in snr_levels:
                noisy, _noise = add_awgn_zscore(X_norm, snr, rng)
                acc = accuracy_arrays(model, noisy, y_te, device)
                accs.append(acc)
                print(f"  {method:12s} seed={seed}  SNR={snr:+3d} dB  acc={acc * 100:.2f}%", flush=True)
            if acc_clean >= 0.8 and accs[-1] < 0.8:
                print(
                    f"      ERROR: highest SNR ({snr_levels[-1]} dB) acc still < 80% "
                    f"while clean is {acc_clean * 100:.1f}%.",
                    flush=True,
                )
            per_seed[seed] = accs
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
        mat = np.array([per_seed[s] for s in method_seeds], dtype=np.float64)
        ddof = 1 if len(method_seeds) > 1 else 0
        results[method]["mean"] = mat.mean(axis=0).tolist()
        results[method]["std"] = mat.std(axis=0, ddof=ddof).tolist()
        results[method]["clean"] = [clean_seed[s] for s in method_seeds]
        results[method]["mean_clean"] = float(np.mean([clean_seed[s] for s in method_seeds]))
        results[method]["per_seed"] = {str(s): per_seed[s] for s in method_seeds}
        results[method]["seeds"] = method_seeds

    payload = {
        "task": task,
        "snr_levels": list(snr_levels),
        "protocol": NOISE_PROTOCOL,
        "methods": results,
    }
    out = protocol_logs(PROTOCOL_VERSION, "main_multisplit") / "noise_robustness.json"
    save_json(payload, out)
    print(f"Wrote {out}", flush=True)
    return payload

