"""Evaluation metrics. Thresholds are always chosen on validation data and then
applied unchanged to the test data."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             f1_score, matthews_corrcoef, precision_score, recall_score,
                             roc_auc_score, roc_curve)


def threshold_at_fpr(y_val: np.ndarray, p_val: np.ndarray, fpr_target: float) -> float:
    """Smallest threshold whose validation FPR does not exceed ``fpr_target``."""
    neg = np.sort(p_val[y_val == 0])[::-1]
    k = int(np.floor(fpr_target * len(neg)))
    if k >= len(neg):
        return float(neg[-1])
    # predictions strictly greater than neg[k] -> at most k false positives
    return float(np.nextafter(neg[k], np.inf))


def threshold_max_f1(y_val: np.ndarray, p_val: np.ndarray) -> float:
    order = np.argsort(-p_val)
    ys = y_val[order]
    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)
    fn = ys.sum() - tp
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    i = int(np.argmax(f1))
    return float(p_val[order][i])


def ece(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> float:
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    e = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def threshold_metrics(y: np.ndarray, p: np.ndarray, thr: float) -> dict:
    yhat = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return {"precision": float(precision_score(y, yhat, zero_division=0)),
            "recall": float(recall_score(y, yhat, zero_division=0)),
            "f1": float(f1_score(y, yhat, zero_division=0)),
            "mcc": float(matthews_corrcoef(y, yhat)) if len(np.unique(yhat)) > 1 else 0.0,
            "fpr": float(fp / max(fp + tn, 1)),
            "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)}


def evaluate(y_test, p_test, y_val, p_val, fpr_targets=(0.01, 0.001)) -> dict:
    """Full metric set; all thresholds come from (y_val, p_val)."""
    out = {"auroc": float(roc_auc_score(y_test, p_test)),
           "auprc": float(average_precision_score(y_test, p_test)),
           "brier": float(brier_score_loss(y_test, p_test)),
           "ece": ece(y_test, p_test),
           "prevalence": float(np.mean(y_test))}
    thr = threshold_max_f1(y_val, p_val)
    out.update({f"{k}": v for k, v in threshold_metrics(y_test, p_test, thr).items()})
    out["threshold_f1opt_val"] = thr
    for f in fpr_targets:
        t = threshold_at_fpr(y_val, p_val, f)
        m = threshold_metrics(y_test, p_test, t)
        tag = f"{f:g}".replace(".", "p")
        out[f"recall_at_valfpr_{tag}"] = m["recall"]
        out[f"test_fpr_at_valfpr_{tag}"] = m["fpr"]
    return out


def recall_at_fpr_oracle(y, p, fpr_target):
    """Test-set recall at exactly ``fpr_target`` (descriptive; NOT used for model selection)."""
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.interp(fpr_target, fpr, tpr))
