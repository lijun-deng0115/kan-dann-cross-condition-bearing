"""Statistical comparisons for fixed-split stability experiments."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

try:
    from scipy import stats as scipy_stats

    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    scipy_stats = None


def _mean_ci(values: np.ndarray, confidence: float = 0.95) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=np.float64)
    n = len(values)
    mean = float(values.mean())
    if n < 2:
        return mean, mean, mean
    if HAS_SCIPY:
        sem = scipy_stats.sem(values, ddof=1)
        h = float(scipy_stats.t.ppf((1 + confidence) / 2.0, n - 1) * sem)
        return mean, mean - h, mean + h
    std = float(values.std(ddof=1))
    h = 1.96 * std / np.sqrt(n)
    return mean, mean - h, mean + h


def _cohens_dz(x: np.ndarray, y: np.ndarray) -> float:
    d = x - y
    if len(d) < 2:
        return float("nan")
    return float(d.mean() / (d.std(ddof=1) + 1e-12))


def aggregate_by_method(rows: list[dict], metric: str = "target_acc") -> dict[str, dict[str, Any]]:
    groups: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        groups[r["method"]].append(float(r[metric]))
    out = {}
    for method, vals in sorted(groups.items()):
        arr = np.array(vals, dtype=np.float64)
        mean, lo, hi = _mean_ci(arr)
        ddof = 1 if len(arr) > 1 else 0
        out[method] = {
            "method": method,
            "n": len(arr),
            "mean": mean,
            "std": float(arr.std(ddof=ddof)) if len(arr) > 1 else 0.0,
            "ci95_low": lo,
            "ci95_high": hi,
            "values": arr.tolist(),
        }
    return out


def paired_comparison(
    rows: list[dict],
    method_a: str,
    method_b: str,
    metric: str = "target_acc",
) -> dict[str, Any]:
    by_seed: dict[int, dict[str, float]] = defaultdict(dict)
    for r in rows:
        ts = int(r.get("train_seed", r.get("seed", -1)))
        by_seed[ts][r["method"]] = float(r[metric])

    paired_a, paired_b = [], []
    for ts, d in sorted(by_seed.items()):
        if method_a in d and method_b in d:
            paired_a.append(d[method_a])
            paired_b.append(d[method_b])

    a = np.array(paired_a, dtype=np.float64)
    b = np.array(paired_b, dtype=np.float64)
    diff = a - b
    result = {
        "method_a": method_a,
        "method_b": method_b,
        "metric": metric,
        "n_pairs": len(diff),
        "mean_diff": float(diff.mean()) if len(diff) else float("nan"),
        "paired_a": a.tolist(),
        "paired_b": b.tolist(),
        "paired_diff": diff.tolist(),
        "cohens_dz": _cohens_dz(a, b) if len(diff) >= 2 else float("nan"),
        "paired_ttest_p": None,
        "wilcoxon_p": None,
    }
    if len(diff) < 2:
        return result
    if not HAS_SCIPY:
        raise ImportError(
            "scipy is required for paired t-test and Wilcoxon signed-rank test. "
            "Install scipy or use aggregate_by_method() for descriptive stats only."
        )
    t_res = scipy_stats.ttest_rel(a, b, nan_policy="omit")
    result["paired_ttest_p"] = float(t_res.pvalue)
    try:
        w_res = scipy_stats.wilcoxon(a, b)
        result["wilcoxon_p"] = float(w_res.pvalue)
    except ValueError:
        result["wilcoxon_p"] = float("nan")
    return result


def stability_report(rows: list[dict], methods: list[str], reference: str = "kan_dann") -> dict[str, Any]:
    agg = aggregate_by_method(rows)
    comparisons = {}
    for m in methods:
        if m == reference:
            continue
        try:
            comparisons[f"{m}_vs_{reference}"] = paired_comparison(rows, m, reference)
        except ImportError as e:
            comparisons["error"] = str(e)
            break
    return {"aggregate": agg, "paired_vs_reference": comparisons}
