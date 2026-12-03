"""Leakage-aware partitioning.

* Chronological datasets: contiguous time blocks; rows sharing a timestamp never
  straddle two partitions.
* Datasets without time: stratified, group-aware split where a group is an exact
  duplicate (same feature vector / same normalised text). Identical observations
  therefore never appear in both training and evaluation data.

The validation partition is further divided into ``val_fit`` (fits fusion / stacking
meta-models) and ``val_cal`` (thresholds, Platt calibration). The test partition is
used once, for final evaluation.
"""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold


def chronological_split(time: np.ndarray, fractions=(0.70, 0.15, 0.15)) -> dict:
    order = np.argsort(time, kind="stable")
    n = len(time)
    cuts = np.cumsum(fractions)[:-1]
    bounds = []
    ts = time[order]
    for c in cuts:
        k = int(round(c * n))
        thr = ts[min(k, n - 1)]
        bounds.append(thr)
    tr = np.where(time < bounds[0])[0]
    va = np.where((time >= bounds[0]) & (time < bounds[1]))[0]
    te = np.where(time >= bounds[1])[0]
    if len(va) < 2 or len(te) == 0:
        raise ValueError("Chronological split produced an empty partition; check the time column / sample size.")
    va_sorted = va[np.argsort(time[va], kind="stable")]
    half = len(va_sorted) // 2
    # avoid splitting a timestamp across val_fit / val_cal
    tcut = time[va_sorted[half]]
    val_fit = va[time[va] < tcut]
    val_cal = va[time[va] >= tcut]
    return {"train": tr, "val_fit": val_fit, "val_cal": val_cal, "test": te,
            "time_bounds": [float(b) for b in bounds] + [float(tcut)]}


def group_stratified_split(y: np.ndarray, groups: np.ndarray, seed: int,
                           n_folds: int = 20, alloc=(14, 3, 3)) -> dict:
    """70/15/15 via 20 stratified group folds (14 train, 3 validation, 3 test)."""
    assert sum(alloc) == n_folds
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold_of = np.empty(len(y), dtype=int)
    for f, (_, idx) in enumerate(sgkf.split(np.zeros(len(y)), y, groups)):
        fold_of[idx] = f
    rng = np.random.RandomState(seed)
    perm = rng.permutation(n_folds)
    tr_f = perm[: alloc[0]]
    va_f = perm[alloc[0]: alloc[0] + alloc[1]]
    te_f = perm[alloc[0] + alloc[1]:]
    va = np.where(np.isin(fold_of, va_f))[0]
    # split validation folds into fit / calibration halves at fold granularity
    va_fit_f, va_cal_f = va_f[: len(va_f) // 2 + 1], va_f[len(va_f) // 2 + 1:]
    return {"train": np.where(np.isin(fold_of, tr_f))[0],
            "val_fit": np.where(np.isin(fold_of, va_fit_f))[0],
            "val_cal": np.where(np.isin(fold_of, va_cal_f))[0],
            "test": np.where(np.isin(fold_of, te_f))[0]}


def random_split(y: np.ndarray, seed: int) -> dict:
    """Naive stratified row-level split (used ONLY to quantify duplicate leakage)."""
    from sklearn.model_selection import train_test_split
    idx = np.arange(len(y))
    tr, rest = train_test_split(idx, test_size=0.30, stratify=y, random_state=seed)
    va, te = train_test_split(rest, test_size=0.50, stratify=y[rest], random_state=seed)
    h = len(va) // 2
    return {"train": tr, "val_fit": va[:h], "val_cal": va[h:], "test": te}
