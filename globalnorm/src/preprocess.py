"""Paderborn .mat -> windowed .npy (Day 1 of Scheme A)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from tqdm import tqdm

import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config as C


def _as_1d(arr) -> np.ndarray:
    x = np.asarray(arr)
    if x.dtype == object:
        x = np.asarray(x.flat[0])
    return np.squeeze(x).astype(np.float64).reshape(-1)


def _name_of(cell) -> str:
    try:
        v = cell
        for _ in range(6):
            if isinstance(v, str):
                return v
            if isinstance(v, bytes):
                return v.decode("utf-8", errors="ignore")
            if isinstance(v, np.ndarray):
                if v.dtype.kind in ("U", "S"):
                    return str(v.reshape(-1)[0])
                if v.size == 1:
                    v = v.reshape(-1)[0]
                    continue
            if hasattr(v, "item"):
                v = v.item()
                continue
            return str(v)
    except Exception:
        return ""
    return str(cell)


def _extract_from_y(y) -> np.ndarray | None:
    """Find vibration_1 (or fallback) inside Paderborn Y struct."""
    y = np.asarray(y)
    n = y.size
    candidates = []
    for i in range(n):
        cell = y.reshape(-1)[i]
        name = ""
        data = None
        if isinstance(cell, np.void) or (hasattr(cell, "dtype") and getattr(cell.dtype, "names", None)):
            names = cell.dtype.names
            if names and "Name" in names:
                name = _name_of(cell["Name"]).lower()
            if names and "Data" in names:
                data = cell["Data"]
        else:
            try:
                name = _name_of(cell[0]).lower()
            except Exception:
                name = ""
            try:
                data = cell[2]
            except Exception:
                data = None
        if data is None:
            continue
        sig = _as_1d(data)
        if sig.size < C.WINDOW:
            continue
        candidates.append((name, sig))

    for key in C.VIBRATION_KEYS:
        for name, sig in candidates:
            if key in name:
                return sig
    if candidates:
        # longest channel as last resort
        candidates.sort(key=lambda t: t[1].size, reverse=True)
        return candidates[0][1]
    return None


def _load_h5_vibration(path: Path) -> np.ndarray | None:
    import h5py

    with h5py.File(path, "r") as f:
        if "Y" not in f:
            # dump the longest numeric dataset
            best = None
            def walk(g):
                nonlocal best
                for k, v in g.items():
                    if isinstance(v, h5py.Dataset) and np.issubdtype(v.dtype, np.number):
                        arr = np.array(v)
                        if arr.size >= C.WINDOW and (best is None or arr.size > best.size):
                            best = arr
                    elif isinstance(v, h5py.Group):
                        walk(v)
            walk(f)
            return _as_1d(best) if best is not None else None

        y = f["Y"]
        # MATLAB v7.3 struct: Y/Name, Y/Data as object references
        if isinstance(y, h5py.Group) and "Name" in y and "Data" in y:
            names_ds = y["Name"]
            data_ds = y["Data"]
            n = names_ds.shape[-1] if names_ds.ndim else 1
            picked = []
            for i in range(n):
                try:
                    ref = names_ds.flat[i] if hasattr(names_ds, "flat") else names_ds[0, i]
                    if isinstance(ref, h5py.Reference):
                        raw = np.array(f[ref]).flatten()
                        name = "".join(chr(int(c)) for c in raw if int(c) > 0).lower()
                    else:
                        name = str(ref).lower()
                    dref = data_ds.flat[i] if hasattr(data_ds, "flat") else data_ds[0, i]
                    sig = _as_1d(np.array(f[dref])) if isinstance(dref, h5py.Reference) else _as_1d(dref)
                    picked.append((name, sig))
                except Exception:
                    continue
            for key in C.VIBRATION_KEYS:
                for name, sig in picked:
                    if key in name and sig.size >= C.WINDOW:
                        return sig
            if picked:
                picked.sort(key=lambda t: t[1].size, reverse=True)
                return picked[0][1]
        return None


def _find_y(obj, depth: int = 0):
    """Official Paderborn files store Y under a struct named after the filename."""
    if obj is None or depth > 8:
        return None
    if isinstance(obj, np.ndarray):
        names = obj.dtype.names
        if names and "Y" in names:
            item = obj.reshape(-1)[0]
            return item["Y"]
        if names and "Name" in names and "Data" in names:
            return obj
        if obj.dtype == object:
            for el in obj.reshape(-1)[:32]:
                found = _find_y(el, depth + 1)
                if found is not None:
                    return found
        if obj.size == 1 and names:
            return _find_y(obj.reshape(-1)[0], depth + 1)
    elif hasattr(obj, "dtype") and getattr(obj.dtype, "names", None) and "Y" in obj.dtype.names:
        return obj["Y"]
    return None


def load_vibration(path: Path) -> np.ndarray:
    try:
        mat = loadmat(path, squeeze_me=False, struct_as_record=True)
    except NotImplementedError:
        sig = _load_h5_vibration(path)
        if sig is None:
            raise RuntimeError(f"v7.3 mat has no vibration: {path}")
        return sig

    y = mat["Y"] if "Y" in mat else None
    if y is None:
        for k, v in mat.items():
            if str(k).startswith("__"):
                continue
            y = _find_y(v)
            if y is not None:
                break

    if y is not None:
        sig = _extract_from_y(y)
        if sig is not None:
            return sig

    raise RuntimeError(f"cannot parse vibration from {path}")


def slice_windows(sig: np.ndarray, window: int, hop: int) -> np.ndarray:
    n = (len(sig) - window) // hop + 1
    if n <= 0:
        return np.empty((0, window), dtype=np.float32)
    idx = np.arange(n)[:, None] * hop + np.arange(window)[None, :]
    return np.ascontiguousarray(sig[idx], dtype=np.float32)


def find_mat_files(raw_root: Path, bearing: str, condition: str) -> list[Path]:
    files = []
    b, c = bearing.upper(), condition.upper()
    for p in raw_root.rglob("*.mat"):
        name = p.name.upper()
        parent = p.parent.name.upper()
        if b not in name and b not in parent:
            continue
        if c not in name and c not in parent:
            continue
        files.append(p)
    return sorted(set(files))


def _sample_without_replacement(length: int, limit: int, rng: np.random.Generator) -> np.ndarray:
    """Select at most ``limit`` windows without creating duplicate observations."""
    if length <= 0:
        raise RuntimeError("no windows to sample")
    if length <= limit:
        return np.arange(length, dtype=np.int64)
    return rng.choice(length, size=limit, replace=False)


def preprocess_condition(raw_root: Path, out_dir: Path, condition: str, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    xs, ys, bids, rids = [], [], [], []
    report = {"condition": condition, "bearings": {}}

    for bearing, label in C.CLASS_MAP.items():
        mats = find_mat_files(raw_root, bearing, condition)
        print(f"  {bearing}: {len(mats)} files", flush=True)
        windows = []
        record_ids = []
        record_manifest = []
        errors = []
        for i, m in enumerate(mats, 1):
            try:
                sig = load_vibration(m)
                w = slice_windows(sig, C.WINDOW, C.HOP)
                if len(w):
                    windows.append(w)
                    record_id = f"{condition}/{bearing}/{m.relative_to(raw_root).as_posix()}"
                    record_ids.append(np.asarray([record_id] * len(w), dtype=str))
                    record_manifest.append({
                        "record_id": record_id,
                        "relative_path": m.relative_to(raw_root).as_posix(),
                        "n_windows": int(len(w)),
                    })
            except Exception as e:
                errors.append(f"{m.name}: {e}")
                print(f"    skip {m.name}: {e}", flush=True)
            if i % 5 == 0 or i == len(mats):
                print(f"    {i}/{len(mats)}", flush=True)
        if not windows:
            raise FileNotFoundError(
                f"[{condition}] no usable .mat for {bearing}. "
                f"Looked under {raw_root}. Put files like "
                f"{condition}_{bearing}_1.mat in data/raw/{bearing}/. "
                f"errors={errors[:3]}"
            )
        all_w = np.concatenate(windows, axis=0)
        all_record_ids = np.concatenate(record_ids, axis=0)
        keep = _sample_without_replacement(len(all_w), C.SAMPLES_PER_CLASS, rng)
        sampled = all_w[keep]
        sampled_record_ids = all_record_ids[keep]
        xs.append(sampled)
        ys.append(np.full(len(sampled), label, dtype=np.int64))
        bids.append(np.array([bearing] * len(sampled)))
        rids.append(sampled_record_ids)
        report["bearings"][bearing] = {
            "n_files": len(mats),
            "n_windows_raw": int(all_w.shape[0]),
            "n_kept": int(sampled.shape[0]),
            "label": int(label),
            "records": record_manifest,
            "n_records_kept": int(len(np.unique(sampled_record_ids))),
        }
        print(f"    kept {sampled.shape[0]} / {all_w.shape[0]} windows", flush=True)

    X = np.concatenate(xs, axis=0)[:, None, :]  # [N, 1, 2048]
    y = np.concatenate(ys, axis=0)
    bearing_id = np.concatenate(bids, axis=0)
    record_id = np.concatenate(rids, axis=0)

    perm = rng.permutation(len(X))
    X, y, bearing_id, record_id = X[perm], y[perm], bearing_id[perm], record_id[perm]

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "X.npy", X)
    np.save(out_dir / "y.npy", y)
    np.save(out_dir / "bearing_id.npy", bearing_id)
    np.save(out_dir / "record_id.npy", record_id)
    (out_dir / "records.json").write_text(
        json.dumps(report["bearings"], indent=2, ensure_ascii=True), encoding="utf-8"
    )
    report["n_total"] = int(len(X))
    report["X_shape"] = list(X.shape)
    return report


def preprocess_all(raw_root: Path | None = None, processed_root: Path | None = None) -> dict:
    raw_root = Path(raw_root or C.DATA_RAW)
    processed_root = Path(processed_root or C.DATA_PROCESSED)
    if not raw_root.exists():
        raise FileNotFoundError(
            f"Raw data folder not found: {raw_root}\n"
            f"Put Paderborn .mat files there. See {C.REPO_ROOT / 'data' / 'README.md'}"
        )

    summary = {"raw_root": str(raw_root), "conditions": {}}
    for cond in C.CONDITIONS:
        out = processed_root / cond
        required = (
            out / "X.npy",
            out / "y.npy",
            out / "bearing_id.npy",
            out / "record_id.npy",
            out / "records.json",
        )
        missing = [path.name for path in required if not path.exists()]
        if not missing:
            print(f"\n=== Skip {cond} (record-aware outputs already complete) ===", flush=True)
            continue
        print(f"\n=== Preprocess {cond}; missing {missing} ===", flush=True)
        report = preprocess_condition(raw_root, out, cond, seed=C.SEED)
        summary["conditions"][cond] = report
        print(json.dumps(report["bearings"], indent=2, ensure_ascii=False), flush=True)

    with open(processed_root / "meta.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nSaved processed arrays to {processed_root}")
    return summary


if __name__ == "__main__":
    preprocess_all()
