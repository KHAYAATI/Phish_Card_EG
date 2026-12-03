"""Auditable explanations (C4).

Two levels, both computed from the deployed models (no generated text is used as
evidence):
1. Modality level: the exact additive decomposition of the evidence-gated logit.
2. Feature level, inside a modality: occlusion attribution, i.e. the change of the
   modality logit when one feature is replaced by its training median. For TF-IDF
   text encoders: term weight x coefficient (exact for a linear model).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def occlusion_attributions(encoder, X_row: pd.DataFrame, top_k: int = 5):
    cols = encoder.columns
    base = float(encoder.predict_logit(X_row)[0])
    med = dict(zip(cols, encoder.pre.median))
    rows = []
    for c in cols:
        if c in encoder.pre.categorical:
            continue
        Xo = X_row.copy()
        Xo[c] = med[c]
        rows.append((c, X_row[c].iloc[0], base - float(encoder.predict_logit(Xo)[0])))
    rows.sort(key=lambda r: -abs(r[2]))
    return base, [{"feature": c, "value": _py(v), "contribution": round(d, 4)} for c, v, d in rows[:top_k]]


def text_attributions(text_encoder, text: str, top_k: int = 5):
    vec, lr = text_encoder.model[0], text_encoder.model[-1]
    x = vec.transform([text])
    w = lr.coef_.ravel()
    idx = x.indices
    contrib = x.data * w[idx]
    names = vec.get_feature_names_out()
    o = np.argsort(-np.abs(contrib))[:top_k]
    return [{"term": str(names[idx[i]]), "contribution": round(float(contrib[i]), 4)} for i in o]


def _py(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return None if np.isnan(v) else float(v)
    return v


def decision_policy(p, thr_warn, thr_review):
    return np.where(p >= thr_review, "analyst_review", np.where(p >= thr_warn, "warning", "normal"))


def build_audit_records(ids, p, decisions, contrib, gates, beta, modality_names,
                        feature_expl=None, provenance=None, max_records=20):
    order = np.argsort(-p)
    recs = []
    for i in order[:max_records]:
        rec = {"id": _py(ids[i]), "score": round(float(p[i]), 6), "decision": str(decisions[i]),
               "fused_logit_bias": round(float(beta), 4),
               "modalities": {m: {"available": bool(gates is None or gates[i, k] > 0 or contrib[i, k] != 0),
                                  "gate_weight": None if gates is None else round(float(gates[i, k]), 4),
                                  "logit_contribution": round(float(contrib[i, k]), 4)}
                              for k, m in enumerate(modality_names)}}
        if feature_expl is not None and i in feature_expl:
            rec["feature_evidence"] = feature_expl[i]
        if provenance:
            rec["provenance"] = provenance
        recs.append(rec)
    return recs
