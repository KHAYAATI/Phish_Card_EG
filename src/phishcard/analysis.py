"""Post-hoc analyses added in the revision (operational reliability, monitoring, explanation
quality and audit completeness).  Every function works on predictions or models produced by
the experiment drivers; nothing is tuned on test labels unless explicitly marked as an
*oracle* reference.

A. frozen-threshold operating points with Wilson intervals                (wilson_ci, operating_points)
B. multiplicity control over all paired comparisons                         (holm)
C. label-budgeted threshold recalibration under temporal shift             (recalibration_experiment)
   + unlabelled prior-shift correction of probabilities (Saerens EM)        (saerens_em)
D. label-free drift monitoring along the test timeline                      (psi, drift_monitor)
E. data-source variability between time batches                            (js_distance, batch_variability)
F. deletion faithfulness of the evidence-gate explanation                   (deletion_faithfulness)
G. rule-based global surrogate of the decision policy                       (rule_surrogate)
H. novelty-stratified evaluation (near-duplicate / seen-entity strata)      (stratified_metrics, ...)
I. single-feature sanity baselines                                          (single_feature_baseline)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

from .metrics import ece, threshold_at_fpr


# ----------------------------------------------------------------------------- A
def wilson_ci(k: int, n: int, conf: float = 0.95):
    """Wilson score interval for a binomial proportion k/n."""
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    z = norm.ppf(0.5 + conf / 2)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(p), float(max(0.0, c - h)), float(min(1.0, c + h))


def operating_points(y_val, s_val, y_test, s_test, alphas=(0.01, 0.001)) -> list:
    """Thresholds frozen on validation at target FPR alpha; test TPR / FPR with counts and CIs."""
    out = []
    for a in alphas:
        thr = threshold_at_fpr(y_val, s_val, a)
        yhat = s_test >= thr
        neg, pos = (y_test == 0), (y_test == 1)
        fp, tp = int((yhat & neg).sum()), int((yhat & pos).sum())
        fpr, fl, fh = wilson_ci(fp, int(neg.sum()))
        tpr, tl, th = wilson_ci(tp, int(pos.sum()))
        out.append({"alpha": a, "threshold": thr, "n_val_neg": int((y_val == 0).sum()),
                    "val_neg_per_fp_budget": a * int((y_val == 0).sum()),
                    "n_test_neg": int(neg.sum()), "n_test_pos": int(pos.sum()),
                    "fp": fp, "tp": tp, "fpr": fpr, "fpr_lo": fl, "fpr_hi": fh,
                    "tpr": tpr, "tpr_lo": tl, "tpr_hi": th,
                    "fpr_ratio_to_target": fpr / a})
    return out


# ----------------------------------------------------------------------------- B
def holm(pvals) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (family-wise error control)."""
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


# ----------------------------------------------------------------------------- C
def saerens_em(p, prior_train, n_iter=100, tol=1e-8):
    """Estimate the target prior from unlabelled posteriors and re-weight them
    (Saerens, Latinne & Decaestecker, 2002). Returns (adjusted_fn, estimated_prior)."""
    p = np.clip(np.asarray(p, float), 1e-9, 1 - 1e-9)
    pi = prior_train

    def adjust(q, pi_new):
        q = np.clip(q, 1e-9, 1 - 1e-9)
        a = q * pi_new / prior_train
        b = (1 - q) * (1 - pi_new) / (1 - prior_train)
        return a / (a + b)

    for _ in range(n_iter):
        new = float(np.mean(adjust(p, pi)))
        if abs(new - pi) < tol:
            pi = new
            break
        pi = new
    return (lambda q: adjust(q, pi)), pi


def conformal_threshold(neg_scores, alpha):
    """Split-conformal upper threshold on legitimate scores: P(score_new > thr) <= alpha
    marginally (exchangeability). Returns +inf when the budget is too small."""
    s = np.sort(np.asarray(neg_scores))
    n = len(s)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    if k > n:
        return np.inf
    return float(s[k - 1])


def recalibration_experiment(t_test, y_test, s_test, y_val, s_val, alphas=(0.01,),
                             budgets=(100, 200, 500, 1000, 2000), pool_frac=0.3,
                             n_draws=200, seed=0) -> tuple[pd.DataFrame, dict]:
    """Label-budgeted target-domain recalibration under temporal shift.

    The test block is ordered by time. Its first ``pool_frac`` forms the *recalibration pool*
    (the first days after deployment); the rest is the *evaluation block*. For each budget n,
    n legitimate pool rows are drawn (their labels are assumed to come from routine analyst
    confirmation) and a threshold is set by (i) the empirical (1-alpha) quantile or (ii) the
    split-conformal rule. The validation-frozen threshold is the reference. Each budget is
    repeated ``n_draws`` times; we report the mean realised FPR/TPR on the evaluation block
    and the violation rate P(FPR > alpha)."""
    order = np.argsort(t_test, kind="stable")
    y, s = y_test[order], s_test[order]
    cut = int(round(pool_frac * len(y)))
    yp, sp_, ye, se = y[:cut], s[:cut], y[cut:], s[cut:]
    neg_pool = sp_[yp == 0]
    rng = np.random.RandomState(seed)
    rows = []

    def rates(thr):
        yhat = se >= thr if np.isfinite(thr) else np.zeros_like(se, bool)
        fpr = float((yhat & (ye == 0)).sum() / max((ye == 0).sum(), 1))
        tpr = float((yhat & (ye == 1)).sum() / max((ye == 1).sum(), 1))
        return fpr, tpr

    for a in alphas:
        thr0 = threshold_at_fpr(y_val, s_val, a)
        f0, t0 = rates(thr0)
        rows.append({"alpha": a, "method": "frozen_validation", "budget": 0, "fpr_mean": f0, "fpr_sd": 0.0,
                     "tpr_mean": t0, "tpr_sd": 0.0, "violation_rate": float(f0 > a), "no_alarm_rate": 0.0})
        thr_or = threshold_at_fpr(ye, se, a)  # oracle on the evaluation block (reference only)
        fo, to = rates(thr_or)
        rows.append({"alpha": a, "method": "oracle_eval_block", "budget": -1, "fpr_mean": fo, "fpr_sd": 0.0,
                     "tpr_mean": to, "tpr_sd": 0.0, "violation_rate": float(fo > a), "no_alarm_rate": 0.0})
        for n in budgets:
            if n > len(neg_pool):
                continue
            res = {"empirical_quantile": [], "conformal": []}
            for _ in range(n_draws):
                draw = rng.choice(neg_pool, n, replace=False)
                q = float(np.quantile(draw, 1 - a, method="higher"))
                res["empirical_quantile"].append(rates(np.nextafter(q, np.inf)))
                res["conformal"].append(rates(np.nextafter(conformal_threshold(draw, a), np.inf)))
            for m, v in res.items():
                v = np.array(v)
                rows.append({"alpha": a, "method": m, "budget": n,
                             "fpr_mean": float(v[:, 0].mean()), "fpr_sd": float(v[:, 0].std()),
                             "tpr_mean": float(v[:, 1].mean()), "tpr_sd": float(v[:, 1].std()),
                             "violation_rate": float((v[:, 0] > a).mean()),
                             "no_alarm_rate": float((v[:, 0] + v[:, 1] == 0).mean())})
    # unlabelled prior-shift correction of probabilities (calibration, not ranking)
    prior_val = float(np.mean(y_val))
    adj, pi_hat = saerens_em(sp_, prior_val)
    cal = {"prior_val": prior_val, "prior_pool_true": float(yp.mean()), "prior_pool_em": pi_hat,
           "prior_eval_true": float(ye.mean()),
           "ece_eval_frozen": ece(ye, se), "ece_eval_em": ece(ye, adj(se)),
           "brier_eval_frozen": float(np.mean((se - ye) ** 2)),
           "brier_eval_em": float(np.mean((adj(se) - ye) ** 2)),
           "n_pool": int(cut), "n_pool_neg": int((yp == 0).sum()), "n_eval": int(len(ye)),
           "n_eval_pos": int(ye.sum())}
    return pd.DataFrame(rows), cal


# ----------------------------------------------------------------------------- D
def psi(ref, cur, n_bins=10, eps=1e-4):
    """Population stability index of a score distribution against a reference sample."""
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / max(len(cur), 1)
    r, c = np.clip(r, eps, None), np.clip(c, eps, None)
    return float(np.sum((c - r) * np.log(c / r)))


def drift_monitor(t_test, y_test, s_test, y_val, s_val, alpha=0.01, n_windows=10) -> tuple[pd.DataFrame, dict]:
    """Equal-count windows along the test timeline. Label-free signals (score PSI against the
    validation reference, alarm rate) versus label-based outcomes (realised FPR / recall at the
    frozen threshold). The question is whether the label-free signals anticipate the windows in
    which the operating point degrades (a novelty/anomaly view of incremental monitoring)."""
    order = np.argsort(t_test, kind="stable")
    y, s, t = y_test[order], s_test[order], t_test[order]
    thr = threshold_at_fpr(y_val, s_val, alpha)
    ref_neg_alarm = float((s_val[y_val == 0] >= thr).mean())
    rows = []
    for w, idx in enumerate(np.array_split(np.arange(len(y)), n_windows)):
        yy, ss = y[idx], s[idx]
        yhat = ss >= thr
        rows.append({"window": w, "t_start": float(t[idx[0]]), "t_end": float(t[idx[-1]]), "n": int(len(idx)),
                     "n_pos": int(yy.sum()), "prevalence": float(yy.mean()),
                     "psi_score": psi(s_val, ss), "alarm_rate": float(yhat.mean()),
                     "fpr": float((yhat & (yy == 0)).sum() / max((yy == 0).sum(), 1)),
                     "recall": float((yhat & (yy == 1)).sum() / max(yy.sum(), 1)),
                     "auprc": float(average_precision_score(yy, ss)) if 0 < yy.sum() < len(yy) else float("nan")})
    df = pd.DataFrame(rows)
    summ = {"threshold": thr, "alpha": alpha, "val_alarm_rate_on_negatives": ref_neg_alarm}
    for sig in ("psi_score", "alarm_rate"):
        for out in ("fpr", "recall", "auprc"):
            ok = df[[sig, out]].dropna()
            if len(ok) >= 4:
                rho, p = spearmanr(ok[sig], ok[out])
                summ[f"spearman_{sig}_vs_{out}"] = {"rho": float(rho), "p": float(p), "n_windows": int(len(ok))}
    summ["windows_fpr_above_2alpha"] = int((df.fpr > 2 * alpha).sum())
    return df, summ


# ----------------------------------------------------------------------------- E
def js_distance(p, q, eps=1e-12):
    p = np.asarray(p, float) + eps
    q = np.asarray(q, float) + eps
    p, q = p / p.sum(), q / q.sum()
    m = 0.5 * (p + q)
    js = 0.5 * np.sum(p * np.log2(p / m)) + 0.5 * np.sum(q * np.log2(q / m))
    return float(np.sqrt(max(js, 0.0)))


def batch_variability(df: pd.DataFrame, batch_col: str, cols: list, top_k: int = 10) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Data-source variability between time batches: for every column, the Jensen-Shannon
    distance between the value distributions of each pair of batches (categoricals: top-k
    levels + 'other' + missing; numerics: decile bins of the pooled data + missing).
    Returns (per-column summary, mean pairwise distance matrix)."""
    batches = sorted(df[batch_col].unique())
    mats = []
    summary = []
    for c in cols:
        x = df[c]
        if pd.api.types.is_numeric_dtype(x) and x.nunique() > 20:
            edges = np.unique(np.nanquantile(x.astype(float), np.linspace(0, 1, 11)))
            codes = np.digitize(x.astype(float), edges[1:-1]).astype(float)
            codes[x.isna().values] = -1
            lev = np.unique(codes)
            key = pd.Series(codes, index=df.index)
        else:
            xs = x.astype("object").where(x.notna(), "__missing__")
            top = xs.value_counts().index[:top_k]
            key = xs.where(xs.isin(top), "__other__")
            lev = key.unique()
        H = np.array([[np.sum(key[df[batch_col] == b] == l) for l in lev] for b in batches], float)
        M = np.array([[js_distance(H[i], H[j]) for j in range(len(batches))] for i in range(len(batches))])
        mats.append(M)
        iu = np.triu_indices(len(batches), 1)
        summary.append({"column": c, "mean_pairwise_js": float(M[iu].mean()), "max_pairwise_js": float(M[iu].max()),
                        "first_vs_last_js": float(M[0, -1])})
    Mmean = pd.DataFrame(np.mean(mats, axis=0), index=batches, columns=batches)
    return pd.DataFrame(summary).sort_values("mean_pairwise_js", ascending=False), Mmean


# ----------------------------------------------------------------------------- F
def deletion_faithfulness(C: np.ndarray, Lmod: np.ndarray, A: np.ndarray, z_nat: np.ndarray,
                          z_drop: np.ndarray, p_nat: np.ndarray, p_drop: np.ndarray, thr: float,
                          seed: int = 0, extra: dict | None = None) -> dict:
    """Deletion test of modality-level explanations.

    C       (n, M) explanation scores to evaluate (gate contributions g_m*alpha_m*l_m)
    Lmod    (n, M) raw encoder logits (naive explanation |l_m|, ignores the gate)
    A       (n, M) availability
    z_drop  (n, M) fused logit after deleting modality m (branch AND its features in the joint
            branch, so the information is really removed)
    For rows with >= 2 available modalities, the 'true' effect of m is |z_nat - z_drop_m|.
    Reported: mean effect of deleting the top / a random / the bottom-ranked modality, the
    top-1 agreement with the largest real effect, Spearman rank agreement (rows with >= 3
    available modalities) and the decision-flip rate at the operating threshold."""
    rng = np.random.RandomState(seed)
    eff = np.abs(z_nat[:, None] - z_drop)
    flip = (p_nat[:, None] >= thr) != (p_drop >= thr)
    keep = A.sum(1) >= 2
    out = {"n_rows": int(keep.sum())}
    if keep.sum() == 0:
        return out
    E, F, Av = eff[keep], flip[keep], A[keep] > 0
    expl = {"gate_contribution": np.abs(C[keep]), "raw_encoder_logit": np.abs(Lmod[keep]),
            "random": rng.rand(*E.shape)}
    for k, v in (extra or {}).items():
        expl[k] = np.abs(v[keep])
    true_top = np.argmax(np.where(Av, E, -np.inf), axis=1)
    for name, S in expl.items():
        S = np.where(Av, S, -np.inf)
        top = np.argmax(S, 1)
        bot = np.argmin(np.where(Av, S, np.inf), 1)
        r = np.arange(len(S))
        rho = []
        for i in np.where(Av.sum(1) >= 3)[0]:
            a = Av[i]
            if np.ptp(E[i, a]) > 0 and np.ptp(S[i, a]) > 0:
                rho.append(spearmanr(S[i, a], E[i, a])[0])
        out[name] = {"effect_delete_top": float(E[r, top].mean()), "effect_delete_bottom": float(E[r, bot].mean()),
                     "flip_rate_delete_top": float(F[r, top].mean()), "flip_rate_delete_bottom": float(F[r, bot].mean()),
                     "top1_agreement_with_true_effect": float((top == true_top).mean()),
                     "spearman_rank_agreement": float(np.nanmean(rho)) if rho else float("nan"),
                     "n_rows_rank": int(len(rho))}
    # random-deletion reference
    rnd = np.array([rng.choice(np.where(a)[0]) for a in Av])
    out["effect_delete_random"] = float(E[np.arange(len(E)), rnd].mean())
    out["chance_top1"] = float(np.mean(1.0 / Av.sum(1)))
    return out


def modality_shapley(fused_logit_masked, A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact modality-level Shapley values of the fused logit.

    Because the model is trained for absent evidence, 'removing' a modality needs no background
    distribution or imputation: the coalition value v(S) is the fused logit computed with only
    the modalities in S available (naturally missing modalities stay missing and get zero
    value). With M <= 4 evidence groups the 2^M coalitions are enumerated exactly.
    Returns (phi (n, M), v_empty (n,)); efficiency: phi.sum(1) = v(N) - v(empty)."""
    from itertools import combinations
    from math import factorial
    n, M = A.shape
    v = {}
    for r in range(M + 1):
        for S in combinations(range(M), r):
            mask = np.zeros(M)
            mask[list(S)] = 1
            v[S] = fused_logit_masked(A * mask[None, :])
    phi = np.zeros((n, M))
    for m in range(M):
        others = [j for j in range(M) if j != m]
        for r in range(M):
            w = factorial(r) * factorial(M - r - 1) / factorial(M)
            for S in combinations(others, r):
                Sm = tuple(sorted(S + (m,)))
                phi[:, m] += w * (v[Sm] - v[S])
    return phi, v[()]


# ----------------------------------------------------------------------------- G
def policy_tier(p, thr_warning, thr_review):
    return np.where(p >= thr_review, 2, np.where(p >= thr_warning, 1, 0))


def rule_surrogate(F_val: pd.DataFrame, tier_val: np.ndarray, F_test: pd.DataFrame, tier_test: np.ndarray,
                   max_depth: int = 3, seed: int = 0) -> tuple[dict, list]:
    """Global rule-based surrogate of the three-tier decision policy. A shallow decision tree
    is fitted on validation rows (inputs: availability flags and encoder logits) to mimic the
    tier produced by the fused, calibrated score. Fidelity is measured on the test rows. Every
    leaf becomes an IF-THEN rule with its test support and confidence (association-rule view)."""
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.tree import DecisionTreeClassifier
    tree = DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=max(20, int(0.005 * len(F_val))),
                                  class_weight="balanced", random_state=seed).fit(F_val, tier_val)
    pred = tree.predict(F_test)
    fid = {"fidelity_accuracy": float(accuracy_score(tier_test, pred)),
           "fidelity_macro_f1": float(f1_score(tier_test, pred, average="macro")),
           "majority_class_accuracy": float(np.mean(tier_test == np.bincount(tier_test).argmax())),
           "n_leaves": int(tree.get_n_leaves()), "depth": int(tree.get_depth())}
    for k in (0, 1, 2):
        m = tier_test == k
        fid[f"recall_tier{k}"] = float((pred[m] == k).mean()) if m.any() else float("nan")
    # extract rules
    t = tree.tree_
    names = list(F_val.columns)
    leaf_test = tree.apply(F_test)
    rules = []

    def walk(node, conds):
        if t.children_left[node] == -1:
            cls = int(np.argmax(t.value[node][0]))
            m = leaf_test == node
            rules.append({"rule": " AND ".join(conds) if conds else "TRUE", "predicts_tier": cls,
                          "test_support": float(m.mean()),
                          "test_confidence": float((tier_test[m] == cls).mean()) if m.any() else float("nan")})
            return
        f, th = names[t.feature[node]], t.threshold[node]
        walk(t.children_left[node], conds + [f"{f} <= {th:.3g}"])
        walk(t.children_right[node], conds + [f"{f} > {th:.3g}"])

    walk(0, [])
    return fid, sorted(rules, key=lambda r: -r["test_support"])


# ----------------------------------------------------------------------------- H
def stratified_metrics(y, preds: dict, mask: np.ndarray, label_in: str, label_out: str) -> list:
    out = []
    for name, p in preds.items():
        for lab, m in ((label_in, mask), (label_out, ~mask)):
            yy = y[m]
            ok = 0 < yy.sum() < len(yy)
            out.append({"method": name, "stratum": lab, "n": int(m.sum()), "n_pos": int(yy.sum()),
                        "auroc": float(roc_auc_score(yy, p[m])) if ok else float("nan"),
                        "auprc": float(average_precision_score(yy, p[m])) if ok else float("nan")})
    return out


def hamming_nn_mask(X: pd.DataFrame, ref_rows, query_rows, max_dist: int = 1, chunk: int = 512) -> np.ndarray:
    A = X.values[ref_rows].astype(np.int8)
    B = X.values[query_rows].astype(np.int8)
    out = np.zeros(len(B), bool)
    for s in range(0, len(B), chunk):
        d = (B[s:s + chunk, None, :] != A[None, :, :]).sum(-1)
        out[s:s + chunk] = d.min(1) <= max_dist
    return out


def text_nn_mask(texts: pd.Series, ref_rows, query_rows, thr: float = 0.9) -> np.ndarray:
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1)
    ref_m = vec.fit_transform(texts.iloc[ref_rows])
    qry_m = vec.transform(texts.iloc[query_rows])
    return (qry_m @ ref_m.T).max(axis=1).toarray().ravel() >= thr


def seen_entity_mask(X: pd.DataFrame, cols: list, ref_rows, query_rows) -> np.ndarray:
    key = X[cols].astype("string").fillna("<NA>").agg("|".join, axis=1)
    seen = set(key.iloc[ref_rows].values)
    return key.iloc[query_rows].isin(seen).values


# ----------------------------------------------------------------------------- I
def single_feature_baseline(X: pd.DataFrame, y, rows_select, rows_test, max_cols: int | None = None) -> dict:
    """Trivial sanity baseline: the single raw column (either orientation) with the best
    AUPRC on the selection rows (validation), evaluated unchanged on the test rows."""
    best = (-1.0, None, 1)
    cols = [c for c in X.columns if c != "text"][:max_cols]
    ys = y[rows_select]
    for c in cols:
        x = X[c]
        v = (x.cat.codes.astype(float).where(x.cat.codes >= 0) if isinstance(x.dtype, pd.CategoricalDtype)
             else pd.to_numeric(x, errors="coerce").astype(float)).values
        vs = v[rows_select]
        if np.all(np.isnan(vs)) or np.nanstd(vs) == 0:
            continue
        lo = np.nanmin(vs) - 1
        for sign in (1, -1):
            sc = np.where(np.isnan(vs), lo, vs) * sign
            ap = average_precision_score(ys, sc)
            if ap > best[0]:
                best = (ap, c, sign)
    ap_v, c, sign = best
    x = X[c]
    v = (x.cat.codes.astype(float).where(x.cat.codes >= 0) if isinstance(x.dtype, pd.CategoricalDtype)
         else pd.to_numeric(x, errors="coerce").astype(float)).values
    lo = np.nanmin(v[rows_select]) - 1
    st = np.where(np.isnan(v[rows_test]), lo, v[rows_test]) * sign
    yt = y[rows_test]
    return {"feature": c, "orientation": int(sign), "val_auprc": float(ap_v),
            "test_auroc": float(roc_auc_score(yt, st)), "test_auprc": float(average_precision_score(yt, st)),
            "test_prevalence": float(yt.mean())}
