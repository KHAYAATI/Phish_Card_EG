"""End-to-end pipeline steps. Each step writes its own outputs to results/,
figures/, manifests/ so steps can be re-run independently."""
from __future__ import annotations

import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import data as D
from .experiments import run_fusion_experiment, run_tabular_baselines
from .explain import build_audit_records, decision_policy, occlusion_attributions, text_attributions
from .leakage import (check_partitions, class_distribution, conflicting_labels, duplicate_overlap,
                      hamming_near_duplicates, missingness, single_feature_leakage_scan,
                      temporal_order_ok, text_near_duplicates)
from .manifest import build_raw_manifest
from .report import fig_bar, fig_gates, fig_pr_curves, fig_reliability, fig_scenarios
from .splits import chronological_split, group_stratified_split, random_split
from .stats import bootstrap_ci, paired_bootstrap
from .utils import environment_info, save_json, set_seed, sha256_array, sha256_file, timer

POP_KEYS = ("preds", "preds_val", "encoders", "eg", "platt", "L_test", "A_test", "L_val", "A_val",
            "Lmod_test", "Lmod_val", "val_idx", "test_idx", "fused_logit_masked")


class Ctx:
    def __init__(self, root=".", config="config.yaml", mode=None, data_dir=None, profile=None):
        self.root = Path(root).resolve()
        with open(self.root / config, encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)
        if mode:
            self.cfg["mode"] = mode
        # profile "paper" reproduces the article; "extended" (more seeds, larger bootstrap, more
        # trees) writes to separate *_extended folders so the paper results are never overwritten
        self.profile = profile or self.cfg.get("profile", "paper")
        suffix = ""
        if self.profile != "paper":
            prof = self.cfg.get("profiles", {}).get(self.profile, {})
            for k, v in prof.items():
                if isinstance(v, dict) and isinstance(self.cfg.get(k), dict):
                    self.cfg[k].update(v)
                else:
                    self.cfg[k] = v
            suffix = "_" + self.profile
        if data_dir:
            self.cfg["data_dir"] = data_dir
        dd = Path(self.cfg["data_dir"])
        self.data_dir = dd if dd.is_absolute() else (self.root / dd).resolve()
        self.quick = self.cfg["mode"] == "quick"
        self.seeds = self.cfg["quick_seeds"] if self.quick else self.cfg["seeds"]
        if self.quick:
            self.cfg["rf"]["n_estimators"] = self.cfg["quick"]["rf_trees"]
            self.cfg["hgb"]["max_iter"] = self.cfg["quick"]["hgb_iter"]
            self.cfg["bootstrap"] = 200
        for d in ("results" + suffix, "figures" + suffix, "manifests" + suffix, "models", "data/processed"):
            (self.root / d).mkdir(parents=True, exist_ok=True)
        self.res = self.root / ("results" + suffix)
        self.fig = self.root / ("figures" + suffix)
        self.man = self.root / ("manifests" + suffix)

    def nrows_tx(self):
        return self.cfg["quick"]["max_rows_tx"] if self.quick else None


# --------------------------------------------------------------------------
def check_files(ctx: Ctx) -> pd.DataFrame:
    rows = []
    for key, e in ctx.cfg["registry"].items():
        for f in e["files"]:
            ok = (ctx.data_dir / f).exists()
            rows.append({"dataset": e["dataset"], "file": f, "present": ok})
    df = pd.DataFrame(rows)
    missing = df[~df.present]
    if len(missing):
        print("MISSING FILES (download from the source URL in config.yaml and place them in",
              ctx.data_dir, "):\n", missing.to_string(index=False))
    else:
        print("All expected files found in", ctx.data_dir)
    return df


def step_manifest(ctx: Ctx):
    df = build_raw_manifest(ctx.data_dir, ctx.cfg["registry"], ctx.cfg["documentation_date"], ctx.man)
    save_json({"environment": environment_info(), "config": ctx.cfg}, ctx.man / "environment.json")
    return df


def _save_split(ctx, name, split, seed):
    rec = {"dataset": name, "seed": seed}
    pdir = ctx.root / "data" / "processed"
    for k, v in split.items():
        if isinstance(v, np.ndarray):
            path = pdir / f"{name}_seed{seed}_{k}_idx.npy"
            np.save(path, v.astype(np.int64))
            rec[f"{k}_n"] = int(len(v))
            rec[f"{k}_sha256_indices"] = sha256_array(v.astype(np.int64))
            rec[f"{k}_file_sha256"] = sha256_file(path)
    return rec


# ------------------------------- audits ------------------------------------
def step_audit_uci(ctx: Ctx):
    ds = D.load_uci(ctx.data_dir)
    out = {"shape": list(ds.X.shape), "positives(phishing)": int(ds.y.sum()),
           "prevalence": float(ds.y.mean()), "missing": int(ds.X.isna().sum().sum()),
           "duplicates": conflicting_labels(ds.groups, ds.y),
           "modalities": {k: len(v) for k, v in ds.modalities.items()}}
    # relationship between .old.arff and the main file
    try:
        oldp = D.find_file(ctx.data_dir, [".old.arff", ".old"])
        old = D.read_arff(oldp)
        rel = {"file": oldp.name, "shape": list(old.shape),
               "result_counts": {str(k): int(v) for k, v in old["Result"].value_counts().items()},
               "same_column_names": list(old.columns) == list(ds.X.columns) + ["Result"]}
        new_full = D.read_arff(D.find_file(ctx.data_dir, ["Training Dataset.arff"]))
        enc_diff = {c: {"old": sorted(map(int, old[c].unique())), "main": sorted(map(int, new_full[c].unique()))}
                    for c in old.columns if set(old[c].unique()) != set(new_full[c].unique())}
        rel["features_with_different_value_sets"] = enc_diff
        rel["n_features_with_different_value_sets"] = len(enc_diff)
        # exact overlap under identity encoding (only meaningful if encodings agree)
        h_new = set(pd.util.hash_pandas_object(new_full, index=False))
        h_old = pd.util.hash_pandas_object(old, index=False)
        rel["exact_row_overlap_identity_encoding"] = int(sum(v in h_new for v in h_old))
        rel["conclusion"] = ("Encodings differ (binary features coded {0,1} vs {-1,1}; several ternary "
                             "vs binary). The file is not a verified independent sample of the same "
                             "feature space and is NOT used for training or evaluation.")
        out["old_arff"] = rel
    except FileNotFoundError as e:
        out["old_arff"] = {"status": str(e)}
    save_json(out, ctx.res / "audit_uci.json")
    return out


def step_audit_sms(ctx: Ctx):
    ds = D.load_sms(ctx.data_dir)
    out = {"n": int(len(ds.y)), "spam": int(ds.y.sum()), "ham": int((1 - ds.y).sum()),
           "duplicates_normalised_text": conflicting_labels(ds.groups, ds.y),
           "messages_with_financial_terms": int(ds.meta["fin_lexicon_mask"].sum()),
           "spam_with_financial_terms": int((ds.meta["fin_lexicon_mask"] & (ds.y == 1)).sum()),
           "note": "Labels are spam/ham. Spam is NOT equivalent to bank-card phishing; the "
                   "financial-term subset is descriptive only (lexicon match, not verified labels)."}
    save_json(out, ctx.res / "audit_sms.json")
    return out


def step_audit_tx(ctx: Ctx):
    out = {}
    ulb = D.load_ulb(ctx.data_dir)
    out["ulb"] = {"shape": list(ulb.X.shape), "frauds": int(ulb.y.sum()), "prevalence": float(ulb.y.mean()),
                  "time_range_s": [float(ulb.time.min()), float(ulb.time.max())],
                  "exact_duplicate_rows": int(ulb.X.assign(_y=ulb.y).duplicated().sum()),
                  "missing": int(ulb.X.isna().sum().sum())}
    del ulb; gc.collect()
    ie = D.load_ieee(ctx.data_dir)
    test_tx = pd.read_csv(D.find_file(ctx.data_dir, ["test_transaction.csv"]), usecols=["TransactionID", "TransactionDT"])
    out["ieee"] = {"shape_after_join": list(ie.X.shape), "frauds": int(ie.y.sum()),
                   "prevalence": float(ie.y.mean()), "rows_with_identity": int(ie.meta["has_identity"].sum()),
                   "identity_coverage": float(ie.meta["has_identity"].mean()),
                   "train_identity_rows": int(pd.read_csv(D.find_file(ctx.data_dir, ["train_identity.csv"]), usecols=[0]).shape[0]),
                   "TransactionDT_range": [float(ie.time.min()), float(ie.time.max())],
                   "test_transaction_rows_unlabelled": int(len(test_tx)),
                   "test_TransactionDT_range": [float(test_tx.TransactionDT.min()), float(test_tx.TransactionDT.max())],
                   "modalities": {k: len(v) for k, v in ie.modalities.items()},
                   "categorical_columns": ie.categorical, **missingness(ie.X)}
    out["ieee"]["note"] = "The Kaggle test_transaction/test_identity files are unlabelled and are not used for evaluation."
    del ie, test_tx; gc.collect()
    ps = pd.read_csv(D.find_file(ctx.data_dir, ["PS_20174392719_1491204439457_log.csv"]),
                     usecols=["step", "type", "amount", "isFraud", "isFlaggedFraud", "oldbalanceOrg", "newbalanceOrig"])
    by_type = ps.groupby("type")["isFraud"].agg(["size", "sum"])
    out["paysim"] = {"rows": int(len(ps)), "frauds": int(ps.isFraud.sum()), "prevalence": float(ps.isFraud.mean()),
                     "steps": [int(ps.step.min()), int(ps.step.max())],
                     "fraud_by_type": {k: {"n": int(r["size"]), "fraud": int(r["sum"])} for k, r in by_type.iterrows()},
                     "isFlaggedFraud_sum": int(ps.isFlaggedFraud.sum()),
                     "frac_fraud_orig_balance_emptied": float(((ps.newbalanceOrig == 0) & (ps.oldbalanceOrg > 0))[ps.isFraud == 1].mean()),
                     "frac_legit_orig_balance_emptied": float(((ps.newbalanceOrig == 0) & (ps.oldbalanceOrg > 0))[ps.isFraud == 0].mean())}
    del ps; gc.collect()
    save_json(out, ctx.res / "audit_tx.json")
    return out


def _leak_report(ds, split, kind):
    r = {"partition_checks": check_partitions(split, len(ds.y)),
         "class_distribution": class_distribution(ds.y, split)}
    if kind == "time":
        r["temporal_order_ok"] = temporal_order_ok(ds.time, split)
    else:
        r.update(duplicate_overlap(ds.X, split, ds.groups))
    return r


# ------------------------------- experiments --------------------------------
def _merge_write(df: pd.DataFrame, path: Path, seeds):
    """Append-mode write: rows of the seeds just run replace older rows of the same seeds,
    so long experiments can be run seed by seed (e.g. --seeds 3)."""
    if path.exists():
        old = pd.read_csv(path)
        old = old[~old.seed.isin(list(seeds))]
        df = pd.concat([old, df], ignore_index=True)
    df.sort_values(["seed"], kind="stable").to_csv(path, index=False)
    return df


def _collect(results, name, ctx):
    rows = pd.DataFrame([r for o in results for r in o["rows"]])
    seeds = rows.seed.unique()
    rows = _merge_write(rows, ctx.res / f"rows_{name}.csv", seeds)
    sc = [r for o in results for r in o.get("scenario_rows", [])]
    if sc:
        _merge_write(pd.DataFrame(sc), ctx.res / f"scenarios_{name}.csv", seeds)
    return rows


def _save_stats(stats, ctx, name):
    for st in stats:
        save_json(st, ctx.res / f"stats_{name}_seed{st['seed']}.json")


def _stats_vs_baseline(o, rows, ctx, name, proposed="EG-J"):
    """Strongest baseline chosen by VALIDATION AUPRC (never by test)."""
    base = rows[(rows.seed == o["seed"]) & (~rows.method.str.startswith("EG")) &
                (~rows.method.str.startswith("single:"))].sort_values("val_auprc", ascending=False)
    b = base.iloc[0]["method"]
    st = {"seed": o["seed"], "strongest_baseline_by_val_auprc": b}
    for metric in ("auprc", "auroc"):
        st[metric] = paired_bootstrap(o["y_test"], o["preds"][proposed], o["preds"][b], metric,
                                      ctx.cfg["bootstrap"], seed=o["seed"])
    st["ci_proposed_auprc"] = bootstrap_ci(o["y_test"], o["preds"][proposed], "auprc", ctx.cfg["bootstrap"], o["seed"])
    st["ci_baseline_auprc"] = bootstrap_ci(o["y_test"], o["preds"][b], "auprc", ctx.cfg["bootstrap"], o["seed"])
    return st


def _audit_log(o, ds, ctx, name, n=15):
    names = list(ds.modalities) + (["joint"] if "joint" in o["encoders"] else [])
    C, G, beta = o["eg"].contributions(o["L_test"], o["A_test"])
    p = o["preds"]["EG-J"]
    dec = decision_policy(p, o["policy"]["thr_warning"], o["policy"]["thr_review"])
    top = np.argsort(-p)[:n]
    fexp = {}
    for i in top:
        row = ds.X.iloc[[o["test_idx"][i]]]
        k = int(np.argmax(np.abs(C[i])))
        m = names[k]
        enc = o["encoders"][m]
        if hasattr(enc, "columns"):
            _, fe = occlusion_attributions(enc, row, 5)
        else:
            fe = text_attributions(enc, row["text"].iloc[0], 5)
        fexp[i] = {"dominant_modality": m, "top_features": fe}
    ids = ds.meta.get("TransactionID", np.arange(len(ds.y)))[o["test_idx"]] if "TransactionID" in ds.meta \
        else o["test_idx"]
    has_joint = "joint" in o["encoders"]
    prov = {"dataset": ds.name, "split": "test", "seed": o["seed"],
            "model": ("EG-J (encoders + joint branch trained on train; gate on val_fit; Platt on val_cal)"
                      if has_joint else "EG (encoders trained on train; gate on val_fit; Platt on val_cal); "
                      "no joint branch is defined for this dataset")}
    recs = build_audit_records(ids, p, dec, C, G, beta, names, fexp, prov, n)
    pol = pd.Series(dec).value_counts().to_dict()
    yt = o["y_test"]
    pol_stats = {k: {"n": int((dec == k).sum()), "fraud_or_phish_rate": float(yt[dec == k].mean()) if (dec == k).any() else None}
                 for k in ("normal", "warning", "analyst_review")}
    # gate summary by evidence pattern (how the gate re-weights when evidence is missing)
    Aev = o["A_test"]
    patt = ["".join("1" if v > 0 else "0" for v in row) for row in Aev]
    gate_summary = {}
    for pt in sorted(set(patt)):
        msk = np.array([q == pt for q in patt])
        gate_summary[pt] = {"n": int(msk.sum()),
                            "mean_gate": {m: float(G[msk, k].mean()) for k, m in enumerate(names)}}
    save_json({"policy_thresholds": o["policy"], "policy_counts": pol, "policy_stats": pol_stats,
               "gate_summary_by_availability_pattern": {"modalities_order": names, "patterns": gate_summary},
               "records": recs}, ctx.res / f"audit_log_{name}.json")
    fig_gates(G, o["A_test"], names, ctx.fig / f"gates_{name}.pdf", f"Gate weights ({name})")
    return pol_stats


def step_uci(ctx: Ctx):
    ds = D.load_uci(ctx.data_dir)
    results, leak, splits_meta, stats = [], [], [], []
    for seed in ctx.seeds:
        set_seed(seed)
        sp = group_stratified_split(ds.y, ds.groups, seed)
        splits_meta.append(_save_split(ctx, "uci", sp, seed))
        lr_ = _leak_report(ds, sp, "group")
        lr_["near_dup_hamming1_test_frac"] = hamming_near_duplicates(ds.X, sp, 1)
        lr_["single_feature_auc_ge_0.99"] = single_feature_leakage_scan(ds.X, ds.y, sp["train"])
        leak.append({"seed": seed, **lr_})
        with timer(f"uci seed {seed}"):
            o = run_fusion_experiment(ds, sp, seed, ctx.cfg, keep_preds=True)
        o["seed"] = seed
        results.append(o)
        rows = pd.DataFrame(o["rows"])
        stats.append(_stats_vs_baseline(o, rows, ctx, "uci"))
        if seed == ctx.cfg["seeds"][0]:
            _save_preds(o, ctx, "uci")
            _figs_main(o, ctx, "uci", "UCI Phishing Websites")
            _audit_log(o, ds, ctx, "uci")
            save_json(o["info"], ctx.res / "eg_params_uci.json")
        for k in POP_KEYS:
            o.pop(k, None)
    _collect(results, "uci", ctx)
    _save_stats(stats, ctx, "uci")
    save_json({"splits": splits_meta, "leakage": leak}, ctx.res / "uci_meta.json")
    pd.DataFrame(splits_meta).to_csv(ctx.man / "derived_splits_uci.csv", index=False)


def step_uci_dup_leakage(ctx: Ctx):
    """Quantify score inflation from duplicate leakage: random row split vs group split."""
    from .experiments import run_tabular_baselines
    ds = D.load_uci(ctx.data_dir)
    rows = []
    for seed in ctx.seeds:
        for protocol, sp in (("random_row_split", random_split(ds.y, seed)),
                             ("duplicate_aware_group_split", group_stratified_split(ds.y, ds.groups, seed))):
            dup = duplicate_overlap(ds.X, sp, ds.groups)["exact_dup_test_in_train_frac"]
            o = run_tabular_baselines(ds, sp, seed, ctx.cfg, kinds=("hgb", "rf"))
            for r in o["rows"]:
                r.update({"protocol": protocol, "test_rows_with_exact_duplicate_in_train": dup})
                rows.append(r)
    df = _merge_write(pd.DataFrame(rows), ctx.res / "uci_duplicate_leakage.csv", ctx.seeds)
    fig_bar(df[df.method == "concat:hgb"], "protocol", "f1", "method", ctx.fig / "uci_dup_leakage.pdf",
            "UCI: effect of split protocol (HGB)", "Test F1")
    return df


def step_sms(ctx: Ctx):
    ds = D.load_sms(ctx.data_dir)
    results, leak, splits_meta, stats, fin = [], [], [], [], []
    for seed in ctx.seeds:
        set_seed(seed)
        sp = group_stratified_split(ds.y, ds.groups, seed)
        splits_meta.append(_save_split(ctx, "sms", sp, seed))
        lr_ = _leak_report(ds, sp, "group")
        lr_["near_dup_char_tfidf_cos0.9_test_frac"] = text_near_duplicates(ds.X["text"], sp, 0.9)
        leak.append({"seed": seed, **lr_})
        with timer(f"sms seed {seed}"):
            o = run_fusion_experiment(ds, sp, seed, ctx.cfg, keep_preds=True)
        o["seed"] = seed
        results.append(o)
        stats.append(_stats_vs_baseline(o, pd.DataFrame(o["rows"]), ctx, "sms"))
        # descriptive sub-analysis on lexicon-matched messages
        mask = ds.meta["fin_lexicon_mask"][sp["test"]]
        from sklearn.metrics import average_precision_score
        yt = o["y_test"]
        for meth in ("concat:tfidf_word+char_lr", "EG-J"):
            if mask.sum() and len(np.unique(yt[mask])) == 2:
                fin.append({"seed": seed, "method": meth, "n_test_fin": int(mask.sum()),
                            "spam_rate_fin": float(yt[mask].mean()),
                            "auprc_fin_subset": float(average_precision_score(yt[mask], o["preds"][meth][mask])),
                            "auprc_rest": float(average_precision_score(yt[~mask], o["preds"][meth][~mask]))})
        if seed == ctx.cfg["seeds"][0]:
            _save_preds(o, ctx, "sms")
            _figs_main(o, ctx, "sms", "SMS Spam Collection")
            _audit_log(o, ds, ctx, "sms")
            save_json(o["info"], ctx.res / "eg_params_sms.json")
            save_json(o["encoders"]["word_tfidf"].top_terms(15), ctx.res / "sms_top_terms.json")
        for k in POP_KEYS:
            o.pop(k, None)
    _collect(results, "sms", ctx)
    pd.DataFrame(fin).to_csv(ctx.res / "sms_financial_subset.csv", index=False)
    _save_stats(stats, ctx, "sms")
    save_json({"splits": splits_meta, "leakage": leak}, ctx.res / "sms_meta.json")
    pd.DataFrame(splits_meta).to_csv(ctx.man / "derived_splits_sms.csv", index=False)


def step_ieee(ctx: Ctx):
    ds = D.load_ieee(ctx.data_dir, nrows=ctx.nrows_tx())
    sp = chronological_split(ds.time, tuple(ctx.cfg["fractions"]))
    splits_meta = [_save_split(ctx, "ieee", sp, 0)]
    leak = _leak_report(ds, sp, "time")
    leak["time_bounds"] = sp["time_bounds"]
    leak["single_feature_auc_ge_0.99"] = single_feature_leakage_scan(ds.X, ds.y, sp["train"])
    leak["identity_coverage_by_partition"] = {k: float(ds.meta["has_identity"][v].mean()) for k, v in sp.items()
                                              if isinstance(v, np.ndarray)}
    results, stats = [], []
    for seed in ctx.seeds:
        set_seed(seed)
        with timer(f"ieee seed {seed}"):
            o = run_fusion_experiment(ds, sp, seed, ctx.cfg, keep_preds=True,
                                      run_scenarios=True)
        o["seed"] = seed
        results.append(o)
        stats.append(_stats_vs_baseline(o, pd.DataFrame(o["rows"]), ctx, "ieee"))
        if seed == ctx.cfg["seeds"][0]:
            _save_preds(o, ctx, "ieee")
            _figs_main(o, ctx, "ieee", "IEEE-CIS (chronological)")
            _audit_log(o, ds, ctx, "ieee")
            save_json(o["info"], ctx.res / "eg_params_ieee.json")
        for k in POP_KEYS:
            o.pop(k, None)
        _collect(results, "ieee", ctx)  # checkpoint after every seed
        _save_stats(stats, ctx, "ieee")
        save_json({"splits": splits_meta, "leakage": leak}, ctx.res / "ieee_meta.json")
        gc.collect()
    pd.DataFrame(splits_meta).to_csv(ctx.man / "derived_splits_ieee.csv", index=False)


def step_ulb(ctx: Ctx):
    ds = D.load_ulb(ctx.data_dir)
    sp = chronological_split(ds.time, tuple(ctx.cfg["fractions"]))
    meta = {"splits": [_save_split(ctx, "ulb", sp, 0)], "leakage": _leak_report(ds, sp, "time")}
    meta["leakage"]["single_feature_auc_ge_0.99"] = single_feature_leakage_scan(ds.X, ds.y, sp["train"])
    res = []
    for seed in ctx.seeds:
        o = run_tabular_baselines(ds, sp, seed, ctx.cfg, keep_preds=(seed == ctx.cfg["seeds"][0]))
        res.append(o)
        if seed == ctx.cfg["seeds"][0]:
            meta["ci_auprc"] = {k: bootstrap_ci(o["y_test"], v, "auprc", ctx.cfg["bootstrap"], 0)
                                for k, v in o["preds"].items() if not k.startswith("_")}
            _save_preds_tab(o, ctx, "ulb", ds, sp)
    _collect(res, "ulb", ctx)
    if "ci_auprc" in meta or not (ctx.res / "ulb_meta.json").exists():
        save_json(meta, ctx.res / "ulb_meta.json")
    pd.DataFrame(meta["splits"]).to_csv(ctx.man / "derived_splits_ulb.csv", index=False)


def step_paysim(ctx: Ctx):
    meta = {}
    allres = []
    for post in (False, True):
        ds = D.load_paysim(ctx.data_dir, include_post_event=post, sample_frac=0.05 if ctx.quick else None)
        sp = chronological_split(ds.time, tuple(ctx.cfg["fractions"]))
        if not post:
            meta["splits"] = [_save_split(ctx, "paysim", sp, 0)]
            meta["leakage"] = _leak_report(ds, sp, "time")
            meta["leakage"]["step_bounds"] = sp["time_bounds"]
        meta[f"single_feature_auc_ge_0.99_post{post}"] = single_feature_leakage_scan(ds.X, ds.y, sp["train"])
        for seed in ctx.seeds:
            kinds = ("lr", "rf", "hgb") if not post else ("hgb",)
            o = run_tabular_baselines(ds, sp, seed, ctx.cfg, kinds=kinds, keep_preds=(seed == ctx.cfg["seeds"][0] and not post))
            allres.append(o)
            if seed == ctx.cfg["seeds"][0] and not post:
                meta["ci_auprc"] = {k: bootstrap_ci(o["y_test"], v, "auprc", ctx.cfg["bootstrap"], 0)
                                    for k, v in o["preds"].items() if not k.startswith("_")}
                _save_preds_tab(o, ctx, "paysim", ds, sp)
        del ds; gc.collect()
    _collect(allres, "paysim", ctx)
    if "ci_auprc" in meta or not (ctx.res / "paysim_meta.json").exists():
        save_json(meta, ctx.res / "paysim_meta.json")
    pd.DataFrame(meta["splits"]).to_csv(ctx.man / "derived_splits_paysim.csv", index=False)


def _figs_main(o, ctx, name, title):
    keep = {k: v for k, v in o["preds"].items() if k in ("EG-J", "EG", "stacking", "late-average")
            or k.startswith("concat:")}
    fig_pr_curves(o["y_test"], keep, ctx.fig / f"pr_{name}.pdf", title)
    cal = {k: o["preds"][k] for k in ("EG-J", "EG-J-no-calibration", "stacking") if k in o["preds"]}
    cb = [k for k in o["preds"] if k.startswith("concat:")]
    if cb:
        cal[cb[-1]] = o["preds"][cb[-1]]
    fig_reliability(o["y_test"], cal, ctx.fig / f"reliability_{name}.pdf", title)


def step_scenario_figures(ctx: Ctx):
    for name, title in (("uci", "UCI: missing-evidence scenarios"), ("ieee", "IEEE-CIS: missing-evidence scenarios"),
                        ("sms", "SMS: missing-view scenarios")):
        p = ctx.res / f"scenarios_{name}.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p)
        df = df[df.method.isin(["EG-J", "EG", "stacking", "late-average", "concat:hgb", "concat:hgb-moddrop"])]
        fig_scenarios(df, ctx.fig / f"scenarios_{name}.pdf", title)


def step_derived_manifest(ctx: Ctx):
    rows = []
    for d in (ctx.root / "data" / "processed", ctx.res, ctx.fig):
        for p in sorted(d.glob("*")):
            if p.is_file():
                rows.append({"file": str(p.relative_to(ctx.root)), "size_bytes": p.stat().st_size,
                             "sha256": sha256_file(p)})
    pd.DataFrame(rows).to_csv(ctx.man / "derived_manifest.csv", index=False)
    save_json(rows, ctx.man / "derived_manifest.json")
    return len(rows)


def _save_preds(o, ctx, name):
    np.savez_compressed(ctx.res / f"preds_{name}.npz", y_test=o["y_test"], y_val=o["y_val"],
                        **{"test__" + k: v for k, v in o["preds"].items()},
                        **{"val__" + k: v for k, v in o["preds_val"].items()})


def permutation_importance_auprc(model, X, y, n_repeats=3, seed=0, max_rows=50000):
    """Model-agnostic permutation importance (drop in test AUPRC)."""
    from sklearn.metrics import average_precision_score
    rng = np.random.RandomState(seed)
    if len(X) > max_rows:
        pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]
        keep = np.concatenate([pos, rng.choice(neg, max_rows - len(pos), replace=False)]) \
            if len(pos) < max_rows else rng.choice(len(X), max_rows, replace=False)
        X, y = X.iloc[keep], y[keep]
    base = average_precision_score(y, model.predict_proba(X))
    out = {}
    for c in model.columns:
        drops = []
        for r in range(n_repeats):
            Xp = X.copy()
            Xp[c] = Xp[c].values[rng.permutation(len(Xp))]
            drops.append(base - average_precision_score(y, model.predict_proba(Xp)))
        out[c] = (float(np.mean(drops)), float(np.std(drops)))
    return out


def _save_preds_tab(o, ctx, name, ds, sp):
    preds = {k: v for k, v in o["preds"].items() if not k.startswith("_")}
    np.savez_compressed(ctx.res / f"preds_{name}.npz", y_test=o["y_test"], y_val=o["y_val"],
                        **{"test__" + k: v for k, v in preds.items()},
                        **{"val__" + k: v for k, v in o["preds_val"].items()})
    m = o["preds"].get("_hgb_model")
    if m is not None:
        imp = permutation_importance_auprc(m, ds.X.iloc[sp["test"]], ds.y[sp["test"]])
        save_json(imp, ctx.res / f"perm_importance_{name}.json")


def step_all_figures(ctx: Ctx):
    """Every figure of the extended set, generated from saved result files only."""
    from . import report as R
    from .metrics import threshold_max_f1
    F = ctx.fig
    made = []
    # ---- class-distribution pies -----------------------------------------
    au = json.load(open(ctx.res / "audit_uci.json", encoding="utf-8")) if (ctx.res / "audit_uci.json").exists() else None
    if au:
        n, pos = au["shape"][0], au["positives(phishing)"]
        R.fig_pie({"phishing": pos, "legitimate": n - pos}, F / "pie_uci_classes.pdf", "UCI Phishing Websites"); made.append("pie_uci_classes")
        d = au["duplicates"]
        R.fig_pie({"unique vectors": d["n_groups"], "duplicate rows": d["n_duplicate_rows"]},
                  F / "pie_uci_duplicates.pdf", "UCI: exact feature-vector duplicates"); made.append("pie_uci_duplicates")
    asms = ctx.res / "audit_sms.json"
    if asms.exists():
        a = json.load(open(asms, encoding="utf-8"))
        R.fig_pie({"spam": a["spam"], "ham": a["ham"]}, F / "pie_sms_classes.pdf", "SMS Spam Collection"); made.append("pie_sms_classes")
    atx = ctx.res / "audit_tx.json"
    if atx.exists():
        a = json.load(open(atx, encoding="utf-8"))
        for k, title in (("ulb", "ULB credit-card"), ("ieee", "IEEE-CIS (train)"), ("paysim", "PaySim")):
            n = a[k]["shape"][0] if "shape" in a[k] else a[k].get("rows", a[k].get("shape_after_join", [0])[0])
            if k == "ieee":
                n = a[k]["shape_after_join"][0]
            R.fig_pie({"fraud": a[k]["frauds"], "legitimate": n - a[k]["frauds"]}, F / f"pie_{k}_classes.pdf", title); made.append(f"pie_{k}_classes")
        R.fig_pie({t: v["n"] for t, v in a["paysim"]["fraud_by_type"].items()}, F / "pie_paysim_types.pdf",
                  "PaySim: transaction types"); made.append("pie_paysim_types")
        R.fig_pie({t: v["fraud"] for t, v in a["paysim"]["fraud_by_type"].items() if v["fraud"] > 0},
                  F / "pie_paysim_fraud_types.pdf", "PaySim: fraud by type"); made.append("pie_paysim_fraud_types")
        R.fig_pie({"with identity": int(a["ieee"]["rows_with_identity"]),
                   "without identity": int(a["ieee"]["shape_after_join"][0] - a["ieee"]["rows_with_identity"])},
                  F / "pie_ieee_identity.pdf", "IEEE-CIS: identity evidence availability"); made.append("pie_ieee_identity")
    # ---- UCI feature correlation matrix ------------------------------------
    try:
        ds = D.load_uci(ctx.data_dir)
        M = ds.X.assign(phishing=ds.y).corr()
        R.fig_heatmap(M, F / "corr_uci.pdf", "UCI features: Pearson correlation"); made.append("corr_uci")
        by = pd.DataFrame({g: ds.X[cols].apply(lambda c: np.corrcoef(c, ds.y)[0, 1]) for g, cols in ds.modalities.items()})
        s = pd.concat([ds.X[c].corr(pd.Series(ds.y)) for c in [ds.X.columns]] if False else
                      [pd.Series({c: np.corrcoef(ds.X[c], ds.y)[0, 1] for c in ds.X.columns})])
        R.fig_barh(s, F / "uci_feature_label_corr.pdf", "UCI: correlation with phishing label", "Pearson r"); made.append("uci_feature_label_corr")
        del ds
    except Exception as e:  # pragma: no cover
        print("corr figure skipped:", e)
    # ---- IEEE missingness heatmap by modality --------------------------------
    try:
        ie = D.load_ieee(ctx.data_dir, nrows=ctx.nrows_tx())
        t = ie.time
        bins = pd.qcut(t, 20, labels=False, duplicates="drop")
        miss = pd.DataFrame({m: ie.X[cols].isna().mean(axis=1).groupby(bins).mean() for m, cols in ie.modalities.items()})
        miss.index = [f"T{i + 1}" for i in miss.index]
        R.fig_heatmap(miss.T, F / "ieee_missingness.pdf", "IEEE-CIS: missing fraction by modality and time bin",
                      cmap="viridis", vmin=0, vmax=1, figsize=(6.5, 1.8), annot=True); made.append("ieee_missingness")
        fr = pd.Series(ie.y).groupby(bins).mean()
        fig, ax = R.plt.subplots(figsize=(3.4, 2.2)); ax.plot(np.arange(len(fr)) + 1, fr.values, marker="o", ms=2)
        ax.set_xlabel("Chronological bin (5% of rows each)"); ax.set_ylabel("Fraud rate"); ax.set_title("IEEE-CIS: fraud rate over time")
        R._save(fig, F / "ieee_fraud_rate_time.pdf"); made.append("ieee_fraud_rate_time")
        amt = ie.X["TransactionAmt"].values.astype(float)
        R.fig_hist_feature({"legitimate": amt[ie.y == 0], "fraud": amt[ie.y == 1]}, F / "ieee_amount_hist.pdf",
                           "IEEE-CIS: TransactionAmt", "log10(amount+1)", logx=True); made.append("ieee_amount_hist")
        del ie; gc.collect()
    except Exception as e:  # pragma: no cover
        print("ieee figures skipped:", e)
    try:
        ps = pd.read_csv(D.find_file(ctx.data_dir, ["PS_20174392719_1491204439457_log.csv"]),
                         usecols=["step", "amount", "isFraud"], nrows=ctx.nrows_tx())
        g = ps.groupby("step")["isFraud"].agg(["size", "sum"])
        fig, ax = R.plt.subplots(figsize=(6.8, 2.2)); ax2 = ax.twinx()
        ax.plot(g.index, g["size"], lw=0.8, color="#4c72b0"); ax.set_ylabel("Transactions / step", color="#4c72b0")
        ax2.plot(g.index, g["sum"] / g["size"], lw=0.8, color="#dd8452"); ax2.set_ylabel("Fraud rate", color="#dd8452")
        ax.set_xlabel("Step (simulated hour)"); ax.set_title("PaySim: volume and fraud rate over time (temporal shift)")
        R._save(fig, F / "paysim_time.pdf"); made.append("paysim_time")
        R.fig_hist_feature({"legitimate": ps.amount.values[ps.isFraud == 0], "fraud": ps.amount.values[ps.isFraud == 1]},
                           F / "paysim_amount_hist.pdf", "PaySim: amount", "log10(amount+1)", logx=True); made.append("paysim_amount_hist")
        del ps; gc.collect()
        ulb = pd.read_csv(D.find_file(ctx.data_dir, ["creditcard.csv"]), usecols=["Time", "Amount", "Class"])
        ulb["Class"] = ulb["Class"].astype(str).str.replace('"', "").astype(int)
        R.fig_hist_feature({"legitimate": ulb.Amount.values[ulb.Class == 0], "fraud": ulb.Amount.values[ulb.Class == 1]},
                           F / "ulb_amount_hist.pdf", "ULB: Amount", "log10(amount+1)", logx=True); made.append("ulb_amount_hist")
        R.fig_hist_feature({"legitimate": ulb.Time.values[ulb.Class == 0] / 3600, "fraud": ulb.Time.values[ulb.Class == 1] / 3600},
                           F / "ulb_time_hist.pdf", "ULB: time of transaction", "Hours since first transaction"); made.append("ulb_time_hist")
    except Exception as e:  # pragma: no cover
        print("tx figures skipped:", e)
    # ---- per-dataset prediction figures ------------------------------------
    for name, title in (("uci", "UCI"), ("sms", "SMS"), ("ieee", "IEEE-CIS"), ("ulb", "ULB"), ("paysim", "PaySim")):
        p = ctx.res / f"preds_{name}.npz"
        if not p.exists():
            continue
        z = np.load(p)
        y = z["y_test"]
        preds = {k[6:]: z[k] for k in z.files if k.startswith("test__") and not k[6:].startswith("single:")
                 and k[6:] not in ("EG-no-gate", "EG-no-reliability", "EG-no-calibration", "EG-J-no-calibration")}
        R.fig_roc(y, preds, F / f"roc_{name}.pdf", f"{title}: ROC (test)"); made.append(f"roc_{name}")
        R.fig_pr_curves(y, preds, F / f"pr_{name}.pdf", f"{title}: precision-recall (test)"); made.append(f"pr_{name}")
        thr = {}
        for k in preds:
            v = z[f"val__{k}"] if f"val__{k}" in z.files else None
            yv = z["y_val"] if "y_val" in z.files else None
            thr[k] = threshold_max_f1(yv, v) if v is not None else 0.5
        R.fig_confusion_grid(y, preds, thr, F / f"cm_{name}.pdf",
                             f"{title}: confusion matrices (threshold " + ("F1-optimal on validation)" if "y_val" in z.files else "0.5)"))
        made.append(f"cm_{name}")
        best = "EG-J" if "EG-J" in preds else "concat:hgb"
        R.fig_score_hist(y, preds[best], F / f"hist_scores_{name}.pdf", f"{title}: score distribution ({best})"); made.append(f"hist_scores_{name}")
        if not (F / f"reliability_{name}.pdf").exists():
            R.fig_reliability(y, preds, F / f"reliability_{name}.pdf", f"{title}: reliability"); made.append(f"reliability_{name}")
    # ---- seeds, costs, importance, policy pies -----------------------------
    for name in ("uci", "sms", "ieee", "ulb", "paysim"):
        p = ctx.res / f"rows_{name}.csv"
        if p.exists():
            rows = pd.read_csv(p)
            rows = rows[rows.dataset == rows.dataset.iloc[0]]
            if rows.seed.nunique() > 1:
                R.fig_seed_box(rows, "auprc", F / f"seeds_{name}.pdf", f"{name}: AUPRC across seeds"); made.append(f"seeds_{name}")
            if "latency_ms_per_1k" in rows:
                R.fig_cost(rows, F / f"cost_{name}.pdf", f"{name}: inference cost"); made.append(f"cost_{name}")
        p = ctx.res / f"perm_importance_{name}.json"
        if p.exists():
            imp = json.load(open(p, encoding="utf-8"))
            s = pd.Series({k: v[0] for k, v in imp.items()}); e = pd.Series({k: v[1] for k, v in imp.items()})
            top = s.abs().sort_values(ascending=False).index[:20]
            R.fig_barh(s[top], F / f"importance_{name}.pdf", f"{name}: permutation importance (HGB)", "Drop in test AUPRC", e[top]); made.append(f"importance_{name}")
        p = ctx.res / f"audit_log_{name}.json"
        if p.exists():
            a = json.load(open(p, encoding="utf-8"))
            R.fig_pie({k: v["n"] for k, v in a["policy_stats"].items() if v["n"] > 0}, F / f"pie_policy_{name}.pdf",
                      f"{name}: decision policy on test"); made.append(f"pie_policy_{name}")
    p = ctx.res / "paysim_meta.json"
    rp = ctx.res / "rows_paysim.csv"
    if rp.exists():
        r = pd.read_csv(rp); r = r[r.method == "concat:hgb"]
        R.fig_bar(r.assign(features=np.where(r.dataset.str.contains("post"), "with post-event balances", "pre-authorisation only")),
                  "features", "auprc", "method", F / "paysim_leakage.pdf", "PaySim: post-event leakage", "Test AUPRC"); made.append("paysim_leakage")
    step_scenario_figures(ctx)
    return made
