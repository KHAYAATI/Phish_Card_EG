"""Unit tests for integrity, leakage prevention and the fusion model.
Run with:  python -m pytest -q tests
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from phishcard.analysis import conformal_threshold, holm, modality_shapley, wilson_ci  # noqa: E402
from phishcard.fusion import EvidenceGatedFusion, dropout_masks  # noqa: E402
from phishcard.leakage import check_partitions, temporal_order_ok  # noqa: E402
from phishcard.metrics import ece, threshold_at_fpr  # noqa: E402
from phishcard.splits import chronological_split, group_stratified_split  # noqa: E402
from phishcard.utils import sha256_file  # noqa: E402


def test_sha256_streaming(tmp_path):
    p = tmp_path / "f.bin"
    data = np.random.RandomState(0).bytes(3_000_000)
    p.write_bytes(data)
    assert sha256_file(p, chunk_size=4096) == hashlib.sha256(data).hexdigest()


def test_chronological_split_order_and_ties():
    t = np.repeat(np.arange(100), 7)  # heavy ties
    s = chronological_split(t)
    assert temporal_order_ok(t, s)
    assert check_partitions(s, len(t))["covers_all_rows"]
    for a in ("train", "val_fit", "val_cal"):
        for b in ("val_fit", "val_cal", "test"):
            if a != b:
                assert not set(t[s[a]]) & set(t[s[b]]) or a == b


def test_group_split_no_group_leak():
    rng = np.random.RandomState(1)
    g = rng.randint(0, 300, 3000)
    y = (g % 3 == 0).astype(int)
    s = group_stratified_split(y, g, seed=0)
    assert check_partitions(s, len(y))["covers_all_rows"]
    assert not set(g[s["train"]]) & set(g[s["test"]])
    assert not set(g[s["train"]]) & set(g[s["val_fit"]])


def test_threshold_at_fpr():
    rng = np.random.RandomState(2)
    y = rng.randint(0, 2, 5000)
    p = rng.rand(5000)
    t = threshold_at_fpr(y, p, 0.01)
    assert ((p >= t) & (y == 0)).sum() / (y == 0).sum() <= 0.01 + 1e-12


def test_ece_perfect():
    p = np.array([0.0] * 50 + [1.0] * 50)
    assert ece(p.astype(int), p) == 0.0


def _toy(n=4000, M=3, seed=0):
    rng = np.random.RandomState(seed)
    y = rng.randint(0, 2, n)
    L = np.column_stack([(2 * y - 1) * s + rng.randn(n) for s in (2.0, 1.0, 0.3)][:M])
    A = np.ones((n, M))
    A[rng.rand(n) < 0.5, 2] = 0
    return L, A, y


def test_eg_gradient_matches_finite_differences():
    L, A, y = _toy(500)
    for gate, rel in ((True, True), (True, False), (False, False)):
        f = EvidenceGatedFusion(gate, rel, l2=1e-2)
        f.M = 3
        w = np.random.RandomState(3).randn(10) * 0.3
        _, g = f._loss_grad(w, L, A, y.astype(float))
        num = np.zeros_like(w)
        for i in range(len(w)):
            e = np.zeros_like(w); e[i] = 1e-6
            num[i] = (f._loss_grad(w + e, L, A, y)[0] - f._loss_grad(w - e, L, A, y)[0]) / 2e-6
        assert np.allclose(g, num, atol=1e-5), (gate, rel, g, num)


def test_eg_absent_modality_has_zero_gate_and_contribution():
    L, A, y = _toy()
    f = EvidenceGatedFusion().fit(L, A, y)
    C, G, b = f.contributions(L, A)
    off = A == 0
    assert np.all(G[off] == 0) and np.all(C[off] == 0)
    assert np.allclose(G.sum(1), 1.0)
    assert np.allclose(C.sum(1) + b, f.decision_function(L, A))
    # changing the logit of an absent modality must not change the prediction
    L2 = L.copy(); L2[off] = 1e3
    assert np.allclose(f.predict_proba(L2, A), f.predict_proba(L, A))


def test_dropout_keeps_one_modality():
    A = np.ones((1000, 4))
    M = dropout_masks(A, 0.9, np.random.RandomState(0))
    assert (M.sum(1) >= 1).all()


def test_wilson_and_holm():
    p, lo, hi = wilson_ci(0, 100)
    assert p == 0 and abs(lo) < 1e-12 and 0 < hi < 0.05
    p, lo, hi = wilson_ci(50, 100)
    assert lo < 0.5 < hi
    adj = holm([0.01, 0.04, 0.03])
    assert np.allclose(adj, [0.03, 0.06, 0.06])


def test_conformal_threshold_budget():
    s = np.arange(1, 101, dtype=float)
    assert conformal_threshold(s, 0.001) == np.inf          # n < 999: no threshold
    assert conformal_threshold(s, 0.05) == 96.0             # ceil(101*0.95)=96th order statistic


def test_modality_shapley_efficiency_and_absent():
    L, A, y = _toy(400)
    f = EvidenceGatedFusion(True, True, l2=1e-2).fit(L[:300], A[:300], y[:300])
    def masked(Am):
        return f.decision_function(L[300:], Am)
    phi, v0 = modality_shapley(masked, A[300:])
    z = f.decision_function(L[300:], A[300:])
    assert np.allclose(phi.sum(1), z - v0, atol=1e-10)
    assert np.all(phi[A[300:] == 0] == 0)
