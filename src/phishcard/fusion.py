r"""Evidence-gated fusion (candidate contribution C1) and fusion baselines.

For modality m with encoder logit :math:`\ell_m(x)` and availability :math:`a_m\in\{0,1\}`:

.. math::
    s_m = \theta_{m0} + \theta_{m1}\,|\ell_m|,\qquad
    g_m = \frac{a_m e^{s_m}}{\sum_j a_j e^{s_j}},\qquad
    z = \sum_m g_m\,\alpha_m\,\ell_m + \beta,\qquad \hat p = \sigma(z).

``s_m`` is a learned reliability score (static term + confidence term), ``g_m`` a gate
that is exactly zero for absent evidence and renormalises over present evidence.
The fused logit decomposes additively into per-modality contributions
``g_m * alpha_m * l_m`` plus the bias, which is what the audit log records.

Training uses modality-dropout augmentation so that the gate sees the evidence
configurations that occur at decision time (e.g. URL-only before a page is fetched).
Modalities are always computed from the SAME observation; rows from different
datasets are never fused.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression


def dropout_masks(A: np.ndarray, p: float, rng: np.random.RandomState) -> np.ndarray:
    """Randomly remove available modalities with prob p, keeping >= 1 available."""
    D = (rng.rand(*A.shape) >= p).astype(A.dtype)
    M = A * D
    empty = (M.sum(1) == 0) & (A.sum(1) > 0)
    for i in np.where(empty)[0]:
        avail = np.where(A[i] > 0)[0]
        M[i, rng.choice(avail)] = 1
    return M


def augment(L, A, y, p=0.3, n_aug=3, seed=0):
    rng = np.random.RandomState(seed)
    Ls, As, ys = [L], [A], [y]
    for _ in range(n_aug):
        Ls.append(L)
        As.append(dropout_masks(A, p, rng))
        ys.append(y)
    return np.vstack(Ls), np.vstack(As), np.concatenate(ys)


class EvidenceGatedFusion:
    def __init__(self, use_gate=True, use_reliability=True, dropout_p=0.3, n_aug=3,
                 l2=1e-3, seed=0, name=None):
        self.use_gate, self.use_reliability = use_gate, use_reliability
        self.dropout_p, self.n_aug, self.l2, self.seed = dropout_p, n_aug, l2, seed
        self.name = name or ("EG" if use_gate and use_reliability else
                             "EG-no-reliability" if use_gate else "EG-no-gate")

    # parameter vector layout: theta0 (M) | theta1 (M) | alpha (M) | beta (1)
    def _unpack(self, w):
        M = self.M
        return w[:M], w[M:2 * M], w[2 * M:3 * M], w[3 * M]

    def _forward(self, w, L, A):
        t0, t1, al, b = self._unpack(w)
        L = np.where(A > 0, L, 0.0)
        U = L * al
        if not self.use_gate:
            z = (A * U).sum(1) + b
            return z, None, U
        s = t0 + (t1 * np.abs(L) if self.use_reliability else 0.0)
        s = np.where(A > 0, s, -np.inf)
        smax = np.max(s, axis=1, keepdims=True)
        smax = np.where(np.isfinite(smax), smax, 0.0)
        e = np.where(A > 0, np.exp(s - smax), 0.0)
        den = e.sum(1, keepdims=True)
        G = np.divide(e, den, out=np.zeros_like(e), where=den > 0)
        z = (G * U).sum(1) + b
        return z, G, U

    def _loss_grad(self, w, L, A, y):
        n = len(y)
        z, G, U = self._forward(w, L, A)
        p = expit(z)
        eps = 1e-12
        loss = -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))
        r = (p - y) / n  # dLoss/dz
        t0, t1, al, b = self._unpack(w)
        Lm = np.where(A > 0, L, 0.0)
        if not self.use_gate:
            g_al = (r[:, None] * A * Lm).sum(0)
            g_t0 = np.zeros(self.M)
            g_t1 = np.zeros(self.M)
        else:
            g_al = (r[:, None] * G * Lm).sum(0)
            zbar = (G * U).sum(1, keepdims=True)
            dz_ds = G * (U - zbar)
            g_t0 = (r[:, None] * dz_ds).sum(0)
            g_t1 = (r[:, None] * dz_ds * np.abs(Lm)).sum(0) if self.use_reliability else np.zeros(self.M)
        g_b = r.sum()
        reg = self.l2 * (np.sum(t0 ** 2) + np.sum(t1 ** 2) + np.sum((al - 1) ** 2))
        grad = np.concatenate([g_t0 + 2 * self.l2 * t0, g_t1 + 2 * self.l2 * t1,
                               g_al + 2 * self.l2 * (al - 1), [g_b]])
        return loss + reg, grad

    def fit(self, L, A, y, modality_names=None):
        self.M = L.shape[1]
        self.modality_names = modality_names or [f"m{i}" for i in range(self.M)]
        La, Aa, ya = augment(L, A.astype(float), y.astype(float), self.dropout_p, self.n_aug, self.seed)
        prior = np.clip(ya.mean(), 1e-6, 1 - 1e-6)
        w0 = np.concatenate([np.zeros(self.M), np.zeros(self.M), np.ones(self.M),
                             [np.log(prior / (1 - prior)) * 0.0]])
        res = minimize(self._loss_grad, w0, args=(La, Aa, ya), jac=True, method="L-BFGS-B",
                       options={"maxiter": 500})
        self.w_, self.opt_result_ = res.x, {"success": bool(res.success), "nit": int(res.nit),
                                            "loss": float(res.fun)}
        return self

    def decision_function(self, L, A):
        return self._forward(self.w_, L, A.astype(float))[0]

    def predict_proba(self, L, A):
        return expit(self.decision_function(L, A))

    def contributions(self, L, A):
        """Exact additive decomposition: z = sum_m contrib[:, m] + beta."""
        z, G, U = self._forward(self.w_, L, A.astype(float))
        C = (A * U) if G is None else (G * U)
        return C, G, self._unpack(self.w_)[3]

    def params(self):
        t0, t1, al, b = self._unpack(self.w_)
        return {"theta0": dict(zip(self.modality_names, t0.round(4))),
                "theta1_confidence": dict(zip(self.modality_names, t1.round(4))),
                "alpha": dict(zip(self.modality_names, al.round(4))), "beta": round(float(b), 4),
                **self.opt_result_}


class LateAverage:
    name = "late-average"

    def fit(self, L, A, y, modality_names=None):
        return self

    def predict_proba(self, L, A):
        P = expit(L) * A
        n = A.sum(1)
        return np.where(n > 0, P.sum(1) / np.maximum(n, 1), 0.5)


class Stacking:
    """Standard stacking: logistic meta-model on modality logits; absent logits = 0."""
    name = "stacking"

    def fit(self, L, A, y, modality_names=None):
        self.m = LogisticRegression(C=1.0, max_iter=2000).fit(np.where(A > 0, L, 0.0), y)
        return self

    def predict_proba(self, L, A):
        return self.m.predict_proba(np.where(A > 0, L, 0.0))[:, 1]


class Platt:
    """Monotone Platt scaling on the fused LOGIT, fitted on the calibration partition.
    Operating on logits (not clipped probabilities) keeps the ranking unchanged."""

    def fit(self, z, y):
        self.m = LogisticRegression(C=1e6, max_iter=1000).fit(np.asarray(z)[:, None], y)
        self.a, self.b = float(self.m.coef_[0, 0]), float(self.m.intercept_[0])
        return self

    def transform(self, z):
        return expit(self.a * np.asarray(z) + self.b)
