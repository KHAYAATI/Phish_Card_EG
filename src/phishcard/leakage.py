"""Automated leakage and integrity checks on partitions."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _row_hash(X: pd.DataFrame) -> np.ndarray:
    return pd.util.hash_pandas_object(X.reset_index(drop=True), index=False).values


def check_partitions(split: dict, n: int) -> dict:
    parts = {k: v for k, v in split.items() if isinstance(v, np.ndarray)}
    out = {}
    names = list(parts)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            out[f"index_overlap_{a}_{b}"] = int(len(np.intersect1d(parts[a], parts[b])))
    allidx = np.concatenate(list(parts.values()))
    out["covers_all_rows"] = bool(len(np.unique(allidx)) == n and len(allidx) == n)
    return out


def duplicate_overlap(X: pd.DataFrame, split: dict, groups: np.ndarray | None = None) -> dict:
    h = groups if groups is not None else _row_hash(X)
    tr = set(h[split["train"]])
    res = {}
    for k in ("val_fit", "val_cal", "test"):
        hk = h[split[k]]
        res[f"exact_dup_{k}_in_train_frac"] = float(np.mean([v in tr for v in hk])) if len(hk) else 0.0
    return res


def hamming_near_duplicates(X: pd.DataFrame, split: dict, max_dist: int = 1,
                            chunk: int = 512) -> float:
    """Fraction of test rows whose nearest training row differs in <= max_dist features."""
    A = X.values[split["train"]].astype(np.int8)
    B = X.values[split["test"]].astype(np.int8)
    hits = 0
    for s in range(0, len(B), chunk):
        b = B[s:s + chunk]
        d = (b[:, None, :] != A[None, :, :]).sum(-1)
        hits += int((d.min(1) <= max_dist).sum())
    return hits / max(len(B), 1)


def text_near_duplicates(texts: pd.Series, split: dict, thr: float = 0.9) -> float:
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1)
    Xtr = vec.fit_transform(texts.iloc[split["train"]])
    Xte = vec.transform(texts.iloc[split["test"]])
    sims = (Xte @ Xtr.T).max(axis=1).toarray().ravel()
    return float(np.mean(sims >= thr))


def temporal_order_ok(time: np.ndarray, split: dict) -> bool:
    if time is None:
        return True
    t = time
    return bool(t[split["train"]].max() <= t[split["val_fit"]].min()
                and t[split["val_fit"]].max() <= t[split["val_cal"]].min()
                and t[split["val_cal"]].max() <= t[split["test"]].min())


def class_distribution(y: np.ndarray, split: dict) -> dict:
    return {k: {"n": int(len(v)), "positives": int(y[v].sum()),
                "prevalence": float(y[v].mean()) if len(v) else float("nan")}
            for k, v in split.items() if isinstance(v, np.ndarray)}


def missingness(X: pd.DataFrame, top: int = 10) -> dict:
    m = X.isna().mean().sort_values(ascending=False)
    return {"overall_missing_frac": float(X.isna().values.mean()),
            "top_missing_columns": {k: float(v) for k, v in m.head(top).items()}}


def conflicting_labels(groups: np.ndarray, y: np.ndarray) -> dict:
    df = pd.DataFrame({"g": groups, "y": y})
    agg = df.groupby("g")["y"].agg(["nunique", "size"])
    conf = agg[agg["nunique"] > 1]
    return {"n_groups": int(len(agg)), "n_duplicate_rows": int(len(df) - len(agg)),
            "n_groups_with_conflicting_labels": int(len(conf)),
            "n_rows_in_conflicting_groups": int(conf["size"].sum())}


def single_feature_leakage_scan(X: pd.DataFrame, y: np.ndarray, idx: np.ndarray,
                                thr: float = 0.99) -> dict:
    """Flag any single numeric feature whose univariate AUROC exceeds ``thr`` on train."""
    from sklearn.metrics import roc_auc_score
    flags = {}
    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]):
            continue
        v = X[c].values[idx].astype(float)
        ok = ~np.isnan(v)
        if ok.sum() < 50 or len(np.unique(y[idx][ok])) < 2:
            continue
        a = roc_auc_score(y[idx][ok], v[ok])
        a = max(a, 1 - a)
        if a >= thr:
            flags[c] = float(a)
    return flags
