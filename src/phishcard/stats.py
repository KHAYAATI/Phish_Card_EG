"""Bootstrap confidence intervals and paired bootstrap comparisons."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

METRICS = {"auprc": average_precision_score, "auroc": roc_auc_score}


def _stratified_resample(y, rng):
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    return np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])


def bootstrap_ci(y, p, metric="auprc", n_boot=1000, seed=0, alpha=0.05):
    f = METRICS[metric]
    rng = np.random.RandomState(seed)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        i = _stratified_resample(y, rng)
        vals[b] = f(y[i], p[i])
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(f(y, p)), float(lo), float(hi)


def paired_bootstrap(y, p_a, p_b, metric="auprc", n_boot=1000, seed=0, alpha=0.05):
    """CI of metric(p_a) - metric(p_b) on identical resamples; two-sided p-value
    estimated as 2*min(P(delta<=0), P(delta>=0))."""
    f = METRICS[metric]
    rng = np.random.RandomState(seed)
    d = np.empty(n_boot)
    for b in range(n_boot):
        i = _stratified_resample(y, rng)
        d[b] = f(y[i], p_a[i]) - f(y[i], p_b[i])
    lo, hi = np.quantile(d, [alpha / 2, 1 - alpha / 2])
    pval = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
    return {"delta": float(f(y, p_a) - f(y, p_b)), "ci_low": float(lo), "ci_high": float(hi),
            "p_value": pval, "n_boot": n_boot}
