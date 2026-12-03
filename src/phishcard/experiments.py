"""Experiment drivers. Every number reported in the paper is produced here and
written to ``results/``; nothing is typed by hand."""
from __future__ import annotations

import gc
import pickle
import time
import tracemalloc

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline, make_union

from .fusion import EvidenceGatedFusion, LateAverage, Platt, Stacking
from .metrics import evaluate, threshold_at_fpr
from .models import TabularModel, TextModel, make_encoder
from .utils import release_memory, rss_gb

FUSION_METHODS = ["late-average", "stacking", "EG-no-gate", "EG-no-reliability", "EG-no-calibration", "EG",
                  "EG-J-no-calibration", "EG-J"]
PROPOSED = "EG-J"


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def natural_availability(ds, idx) -> np.ndarray:
    """a_m = 1 iff at least one feature of modality m is observed for the row."""
    A = np.ones((len(idx), len(ds.modalities)), dtype=float)
    for k, (m, cols) in enumerate(ds.modalities.items()):
        if ds.name.startswith("sms"):
            continue
        sub = ds.X.iloc[idx][cols]
        A[:, k] = sub.notna().any(axis=1).values.astype(float)
    return A


def scenario_masks(A_nat: np.ndarray, names: list, seed: int) -> dict:
    sc = {"natural": A_nat.copy()}
    for k, m in enumerate(names):
        a = A_nat.copy(); a[:, k] = 0
        sc[f"drop:{m}"] = a
        b = np.zeros_like(A_nat); b[:, k] = A_nat[:, k]
        sc[f"only:{m}"] = b
    rng = np.random.RandomState(seed + 999)
    from .fusion import dropout_masks
    sc["random_drop_p0.3"] = dropout_masks(A_nat, 0.3, rng)
    return sc


def mask_frame(X: pd.DataFrame, A: np.ndarray, modalities: dict) -> pd.DataFrame:
    """Set every feature of an unavailable modality to NaN (for concatenation models)."""
    X = X.copy()
    for k, (m, cols) in enumerate(modalities.items()):
        off = A[:, k] == 0
        if off.any():
            for c in cols:
                X.loc[off, c] = np.nan  # works for numeric and categorical dtypes
    return X


def timed_predict(fn, n_rows):
    tracemalloc.start()
    t0 = time.perf_counter()
    out = fn()
    dt = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return out, {"latency_ms_per_1k": 1000 * dt / max(n_rows, 1) * 1000, "peak_mem_mb": peak / 2**20}


def model_size_mb(obj) -> float:
    try:
        return len(pickle.dumps(obj, protocol=4)) / 2**20
    except Exception:
        return float("nan")


class SMSConcat:
    """Strong text baseline: union of word (1-2) and char_wb (2-5) TF-IDF + LR."""
    kind = "tfidf_word+char_lr"

    def fit(self, X, y, rows=None):
        if rows is not None:
            X = X.iloc[rows]
        self.m = make_pipeline(
            make_union(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                       TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)),
            LogisticRegression(C=10.0, max_iter=3000))
        self.m.fit(X["text"], y)
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(X["text"])[:, 1]


# ----------------------------------------------------------------------------
# main fusion experiment (one dataset, one seed, one split)
# ----------------------------------------------------------------------------
def run_fusion_experiment(ds, split, seed, cfg, enc_kind="hgb", concat_kinds=("lr", "rf", "hgb"),
                          run_scenarios=True, keep_preds=False, extra_tag=""):
    fcfg = cfg["fusion"]
    hgb_p = {"max_iter": cfg["hgb"]["max_iter"], "lr": cfg["hgb"]["lr"]}
    rf_p = {"n_estimators": cfg["rf"]["n_estimators"]}
    tr, vf, vc, te = split["train"], split["val_fit"], split["val_cal"], split["test"]
    X, y = ds.X, ds.y
    names = list(ds.modalities)
    all_cols = [c for c in X.columns if c != "text"]
    preds, costs, info = {}, {}, {}

    # ---- concatenation baselines --------------------------------------------
    concat_models = {}
    if ds.name.startswith("sms"):
        m = SMSConcat().fit(X, y[tr], rows=tr)
        concat_models["concat:tfidf_word+char_lr"] = m
    else:
        for kind in concat_kinds:
            params = hgb_p if kind == "hgb" else rf_p if kind == "rf" else {}
            m = TabularModel(kind, all_cols, ds.categorical, seed, params).fit(X, y[tr], rows=tr)
            concat_models[f"concat:{kind}"] = m
    for name, m in concat_models.items():
        preds[name] = {"val_cal": m.predict_proba(X.iloc[vc])}
        preds[name]["test"], costs[name] = timed_predict(lambda: m.predict_proba(X.iloc[te]), len(te))
        costs[name]["size_mb"] = model_size_mb(m)
        release_memory()
        print(f"  [{ds.name}] {name} done, RSS {rss_gb():.2f} GB", flush=True)

    # ---- modality encoders ----------------------------------------------------
    encoders, L = {}, {k: [] for k in ("val_fit", "val_cal", "test")}
    enc_cost = {"latency_ms_per_1k": 0.0, "peak_mem_mb": 0.0, "size_mb": 0.0}
    for m in names:
        cols = ds.modalities[m]
        kind = enc_kind
        if ds.name.startswith("sms") and m == "structure":
            kind = "hgb"
        enc = make_encoder(ds.name, m, cols, [c for c in ds.categorical if c in cols], seed, kind,
                           hgb_p if kind == "hgb" else {})
        enc.fit(X, y[tr], rows=tr)
        encoders[m] = enc
        for part, idx in (("val_fit", vf), ("val_cal", vc)):
            L[part].append(enc.predict_logit(X.iloc[idx]))
        lt, c = timed_predict(lambda: enc.predict_logit(X.iloc[te]), len(te))
        L["test"].append(lt)
        enc_cost["latency_ms_per_1k"] += c["latency_ms_per_1k"]
        enc_cost["peak_mem_mb"] = max(enc_cost["peak_mem_mb"], c["peak_mem_mb"])
        enc_cost["size_mb"] += model_size_mb(enc)
        # single-modality baseline
        preds[f"single:{m}"] = {"val_cal": 1 / (1 + np.exp(-L["val_cal"][-1])), "test": 1 / (1 + np.exp(-lt))}
        release_memory()
        print(f"  [{ds.name}] encoder {m} done, RSS {rss_gb():.2f} GB", flush=True)
    L = {k: np.column_stack(v) for k, v in L.items()}
    A = {"val_fit": natural_availability(ds, vf), "val_cal": natural_availability(ds, vc),
         "test": natural_availability(ds, te)}

    # ---- joint (full-evidence) branch trained with modality dropout -----------
    joint = None
    if not ds.name.startswith("sms"):
        from .fusion import dropout_masks
        rng = np.random.RandomState(seed + 7)
        tr_aug = rng.choice(tr, len(tr) // 2, replace=False)
        aug_avail = dropout_masks(natural_availability(ds, tr_aug), fcfg["dropout_p"], rng)
        yj = np.concatenate([y[tr], y[tr_aug]])
        # train rows + a 50% copy whose dropped modalities are set to missing (in-array)
        joint = TabularModel("hgb", all_cols, ds.categorical, seed, hgb_p).fit(
            X, yj, rows=tr, aug_rows=tr_aug, aug_avail=aug_avail, modalities=ds.modalities)
        release_memory()
        print(f"  [{ds.name}] joint branch done, RSS {rss_gb():.2f} GB", flush=True)
        preds["concat:hgb-moddrop"] = {"val_cal": joint.predict_proba(X.iloc[vc])}
        preds["concat:hgb-moddrop"]["test"], costs["concat:hgb-moddrop"] = timed_predict(
            lambda: joint.predict_proba(X.iloc[te]), len(te))
        costs["concat:hgb-moddrop"]["size_mb"] = model_size_mb(joint)
        concat_models["concat:hgb-moddrop"] = joint

    def joint_logit(idx, Amask):
        Xm = X.iloc[idx] if Amask is None else mask_frame(X.iloc[idx], Amask, ds.modalities)
        return joint.predict_logit(Xm)

    def with_joint(Lm, Am, idx, scenario_mask=None):
        """Append the joint branch; available iff at least one modality is available."""
        lj = joint_logit(idx, scenario_mask)
        aj = (Am.sum(1) > 0).astype(float)
        return np.column_stack([Lm, lj]), np.column_stack([Am, aj])
    info["availability_test_mean"] = dict(zip(names, A["test"].mean(0).round(4)))

    # ---- fusion models (fit on val_fit only) ----------------------------------
    fusers = {
        "late-average": LateAverage(),
        "stacking": Stacking(),
        "EG-no-gate": EvidenceGatedFusion(False, False, fcfg["dropout_p"], fcfg["n_aug"], fcfg["l2"], seed),
        "EG-no-reliability": EvidenceGatedFusion(True, False, fcfg["dropout_p"], fcfg["n_aug"], fcfg["l2"], seed),
        "EG-no-calibration": EvidenceGatedFusion(True, True, fcfg["dropout_p"], fcfg["n_aug"], fcfg["l2"], seed),
    }
    for n_, f in fusers.items():
        f.fit(L["val_fit"], A["val_fit"], y[vf], names)
    eg = fusers["EG-no-calibration"]
    platt = Platt().fit(eg.decision_function(L["val_cal"], A["val_cal"]), y[vc])
    info["eg_params"] = eg.params()
    egj, platt_j = None, None
    if joint is not None:
        from .fusion import dropout_masks
        rng = np.random.RandomState(seed + 11)
        Ls, As, ys = [], [], []
        masks = [A["val_fit"]] + [dropout_masks(A["val_fit"], fcfg["dropout_p"], rng) for _ in range(fcfg["n_aug"])]
        for k, Mk in enumerate(masks):
            Lk, Ak = with_joint(L["val_fit"], Mk, vf, None if k == 0 else Mk)
            Ls.append(Lk); As.append(Ak); ys.append(y[vf])
        egj = EvidenceGatedFusion(True, True, fcfg["dropout_p"], 0, fcfg["l2"], seed, name="EG-J")
        egj.fit(np.vstack(Ls), np.vstack(As), np.concatenate(ys), names + ["joint"])
        Lvc, Avc = with_joint(L["val_cal"], A["val_cal"], vc)
        platt_j = Platt().fit(egj.decision_function(Lvc, Avc), y[vc])
        info["egj_params"] = egj.params()

    def fused_predict(method, Lx, Ax, idx=None, scen=None):
        if method == "EG":
            return platt.transform(eg.decision_function(Lx, Ax))
        if method.startswith("EG-J"):
            if egj is None:
                return platt.transform(eg.decision_function(Lx, Ax)) if method == "EG-J" else eg.predict_proba(Lx, Ax)
            Lj, Aj = with_joint(Lx, Ax, idx, scen)
            zj = egj.decision_function(Lj, Aj)
            return platt_j.transform(zj) if method == "EG-J" else 1 / (1 + np.exp(-zj))
        return fusers[method].predict_proba(Lx, Ax)

    for method in FUSION_METHODS:
        preds[method] = {"val_cal": fused_predict(method, L["val_cal"], A["val_cal"], vc)}
        t0 = time.perf_counter()
        preds[method]["test"] = fused_predict(method, L["test"], A["test"], te)
        dt = time.perf_counter() - t0
        jc = costs.get("concat:hgb-moddrop", {}) if method.startswith("EG-J") and joint is not None else {}
        # dt already includes the joint-branch inference for EG-J (done inside fused_predict)
        costs[method] = {"latency_ms_per_1k": enc_cost["latency_ms_per_1k"] + 1e6 * dt / len(te),
                         "peak_mem_mb": max(enc_cost["peak_mem_mb"], jc.get("peak_mem_mb", 0)),
                         "size_mb": enc_cost["size_mb"] + jc.get("size_mb", 0)
                         + model_size_mb(egj if method.startswith("EG-J") and egj is not None else fusers.get(method, eg))}

    # ---- evaluation on natural availability -----------------------------------
    rows = []
    for method, pr in preds.items():
        r = evaluate(y[te], pr["test"], y[vc], pr["val_cal"], tuple(cfg["fpr_targets"]))
        r.update({"dataset": ds.name + extra_tag, "seed": seed, "method": method, "scenario": "natural",
                  "val_auprc": float(average_precision_score(y[vc], pr["val_cal"]))})
        r.update({k: v for k, v in costs.get(method, {}).items()})
        rows.append(r)

    # ---- missing-evidence scenarios --------------------------------------------
    scen_rows = []
    if run_scenarios:
        sc_vc = scenario_masks(A["val_cal"], names, seed)
        sc_te = scenario_masks(A["test"], names, seed)
        for sname in sc_te:
            if sname == "natural":
                continue
            Av, At = sc_vc[sname], sc_te[sname]
            if At.sum() == 0:
                continue
            for method in FUSION_METHODS:
                pv = fused_predict(method, L["val_cal"], Av, vc, Av)
                pt = fused_predict(method, L["test"], At, te, At)
                r = evaluate(y[te], pt, y[vc], pv, tuple(cfg["fpr_targets"]))
                r.update({"dataset": ds.name + extra_tag, "seed": seed, "method": method, "scenario": sname})
                scen_rows.append(r)
            if not ds.name.startswith("sms"):
                for name, m in concat_models.items():
                    pv = m.predict_proba(mask_frame(X.iloc[vc], Av, ds.modalities))
                    pt = m.predict_proba(mask_frame(X.iloc[te], At, ds.modalities))
                    r = evaluate(y[te], pt, y[vc], pv, tuple(cfg["fpr_targets"]))
                    r.update({"dataset": ds.name + extra_tag, "seed": seed, "method": name, "scenario": sname})
                    scen_rows.append(r)

    out = {"rows": rows, "scenario_rows": scen_rows, "info": info}
    if keep_preds:
        out["preds"] = {k: v["test"] for k, v in preds.items()}
        out["preds_val"] = {k: v["val_cal"] for k, v in preds.items()}
        out["y_test"], out["y_val"] = y[te], y[vc]
        out["L_test"], out["A_test"], out["test_idx"] = L["test"], A["test"], te
        out["eg"], out["platt"], out["encoders"] = (egj or eg), (platt_j or platt), encoders
        out["Lmod_test"], out["Lmod_val"], out["A_val"], out["val_idx"] = L["test"], L["val_cal"], A["val_cal"], vc
        out["L_val"] = L["val_cal"]
        if egj is not None:
            out["L_test"], out["A_test"] = with_joint(L["test"], A["test"], te)
            out["L_val"], out["A_val"] = with_joint(L["val_cal"], A["val_cal"], vc)
            out["encoders"] = {**encoders, "joint": joint}

        def fused_logit_masked(Amod):
            """Fused (pre-Platt) test logit of the proposed model when the modalities with
            Amod == 0 are deleted, both as branches and as inputs of the joint branch."""
            if egj is None:
                return eg.decision_function(L["test"], Amod)
            Lj, Aj = with_joint(L["test"], Amod, te, Amod)
            return egj.decision_function(Lj, Aj)
        out["fused_logit_masked"] = fused_logit_masked
        out["policy"] = {
            "thr_warning": threshold_at_fpr(y[vc], preds[PROPOSED]["val_cal"], cfg["policy_fpr"]["warning"]),
            "thr_review": threshold_at_fpr(y[vc], preds[PROPOSED]["val_cal"], cfg["policy_fpr"]["analyst_review"])}
    return out


# ----------------------------------------------------------------------------
# single-modality transaction experiment (ULB, PaySim): C5
# ----------------------------------------------------------------------------
def run_tabular_baselines(ds, split, seed, cfg, kinds=("lr", "rf", "hgb"), keep_preds=False, extra_tag=""):
    tr, vc, te = split["train"], split["val_cal"], split["test"]
    vfull = np.concatenate([split["val_fit"], split["val_cal"]])
    X, y = ds.X, ds.y
    cols = list(X.columns)
    rows, preds, preds_val = [], {}, {}
    for kind in kinds:
        params = ({"max_iter": cfg["hgb"]["max_iter"], "lr": cfg["hgb"]["lr"]} if kind == "hgb"
                  else {"n_estimators": cfg["rf"]["n_estimators"]} if kind == "rf" else {})
        t0 = time.perf_counter()
        m = TabularModel(kind, cols, ds.categorical, seed, params).fit(X, y[tr], rows=tr)
        fit_s = time.perf_counter() - t0
        pv = m.predict_proba(X.iloc[vfull])
        pt, c = timed_predict(lambda: m.predict_proba(X.iloc[te]), len(te))
        r = evaluate(y[te], pt, y[vfull], pv, tuple(cfg["fpr_targets"]))
        r.update({"dataset": ds.name + extra_tag, "seed": seed, "method": f"concat:{kind}",
                  "scenario": "natural", "fit_seconds": fit_s, "size_mb": model_size_mb(m),
                  "val_auprc": float(average_precision_score(y[vfull], pv)), **c})
        rows.append(r)
        preds[f"concat:{kind}"] = pt
        preds_val[f"concat:{kind}"] = pv
        if kind == "hgb" and keep_preds:
            preds["_hgb_model"] = m
        release_memory()
    out = {"rows": rows}
    if keep_preds:
        out["preds"], out["y_test"] = preds, y[te]
        out["preds_val"], out["y_val"] = preds_val, y[vfull]
    return out
