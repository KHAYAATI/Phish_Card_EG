"""Revision analyses (operational reliability, monitoring, explanation quality, audit
completeness). Two steps:

* ``step_xai_audit``  re-fits the fusion experiment per seed (identical seeds and splits as the
  main run, without the missing-evidence scenarios) and keeps the fitted models in memory to
  run model-level analyses: deletion faithfulness of the gate explanation, a rule-based
  surrogate of the decision policy, novelty-stratified evaluation, single-feature sanity
  baselines and, for IEEE-CIS, threshold recalibration, drift monitoring and data-source
  variability. Compact per-seed predictions are written to ``results/extra``.
* ``step_operational`` uses saved predictions only: frozen-threshold operating points with
  Wilson intervals, Holm-adjusted p-values over every paired comparison, recalibration and
  drift monitoring for ULB and PaySim, and single-feature baselines for ULB and PaySim.
"""
from __future__ import annotations

import gc
import json

import numpy as np
import pandas as pd

from . import analysis as AN
from . import data as D
from .experiments import run_fusion_experiment
from .splits import chronological_split, group_stratified_split
from .utils import release_memory, rss_gb, save_json, set_seed, timer

IEEE_ENTITY = ["card1", "card2", "card3", "card5", "addr1"]
IEEE_VARIABILITY_COLS = ["ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain", "DeviceType",
                         "TransactionAmt", "dist1", "C1", "C13", "D1", "D15", "M4", "id_31"]


def _extra(ctx):
    p = ctx.res / "extra"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _baseline_name(ctx, name, seed, o):
    f = ctx.res / f"stats_{name}_seed{seed}.json"
    if f.exists():
        return json.load(open(f, encoding="utf-8"))["strongest_baseline_by_val_auprc"]
    from sklearn.metrics import average_precision_score
    cands = {k: average_precision_score(o["y_val"], v) for k, v in o["preds_val"].items()
             if not k.startswith("EG") and not k.startswith("single:")}
    return max(cands, key=cands.get)


def _faithfulness(o, names, seed):
    egm = o["eg"]
    M = len(names)
    C, _, _ = egm.contributions(o["L_test"], o["A_test"])
    Amod = o["A_test"][:, :M]
    z_nat = egm.decision_function(o["L_test"], o["A_test"])
    z_drop = np.zeros((len(z_nat), M))
    for m in range(M):
        Ad = Amod.copy()
        Ad[:, m] = 0
        z_drop[:, m] = o["fused_logit_masked"](Ad)
    p_nat, p_drop = o["platt"].transform(z_nat), np.column_stack([o["platt"].transform(z_drop[:, m]) for m in range(M)])
    phi, v0 = AN.modality_shapley(o["fused_logit_masked"], Amod)
    res = AN.deletion_faithfulness(C[:, :M], o["Lmod_test"], Amod, z_nat, z_drop, p_nat, p_drop,
                                   o["policy"]["thr_warning"], seed, extra={"modality_shapley": phi})
    res["shapley_efficiency_max_abs_error"] = float(np.max(np.abs(phi.sum(1) - (z_nat - v0))))
    res["mean_abs_shapley"] = dict(zip(names, np.abs(phi).mean(0).round(4).tolist()))
    res["share_of_rows_top_shapley"] = dict(zip(names, np.bincount(np.argmax(np.abs(phi), 1), minlength=M)
                                                .astype(float).__truediv__(len(phi)).round(4).tolist()))
    res["modalities"] = names
    res["mean_abs_contribution"] = dict(zip(names + (["joint"] if C.shape[1] > M else []),
                                            np.abs(C).mean(0).round(4).tolist()))
    return res


def _surrogate_features(L, A, names):
    F = {}
    for k, m in enumerate(names):
        F[f"avail_{m}"] = A[:, k]
        F[f"logit_{m}"] = np.where(A[:, k] > 0, L[:, k], 0.0)
    if L.shape[1] > len(names):
        F["logit_joint"] = L[:, len(names)]
    return pd.DataFrame(F)


def _surrogate(o, names, seed):
    """Two surrogates: on modality-level evidence only (interpretable inputs) and with the joint
    branch logit added."""
    thr_w, thr_r = o["policy"]["thr_warning"], o["policy"]["thr_review"]
    tv = AN.policy_tier(o["preds_val"]["EG-J"], thr_w, thr_r)
    tt = AN.policy_tier(o["preds"]["EG-J"], thr_w, thr_r)
    M = len(names)
    out, rules = {"tier_share_test": np.bincount(tt, minlength=3).tolist()}, {}
    variants = {"modality_evidence": (o["L_val"][:, :M], o["L_test"][:, :M])}
    if o["L_test"].shape[1] > M:
        variants["with_joint"] = (o["L_val"], o["L_test"])
    for k, (Lv, Lt) in variants.items():
        Fv = _surrogate_features(Lv, o["A_val"], names)
        Ft = _surrogate_features(Lt, o["A_test"], names)
        fid, r = AN.rule_surrogate(Fv, tv, Ft, tt, max_depth=3, seed=seed)
        out[k], rules[k] = fid, r
    return out, rules


def step_xai_audit(ctx, datasets=("uci", "sms", "ieee"), ieee_seeds=None):
    out_dir = _extra(ctx)
    for name in datasets:
        if name == "uci":
            ds = D.load_uci(ctx.data_dir)
        elif name == "sms":
            ds = D.load_sms(ctx.data_dir)
        else:
            ds = D.load_ieee(ctx.data_dir, nrows=ctx.nrows_tx())
        names = list(ds.modalities)
        seeds = ctx.seeds if (name != "ieee" or ieee_seeds is None) else ieee_seeds
        faith, surr, strat, single, recal, recal_cal, drift, drift_s, consist = [], [], [], [], [], [], [], [], []
        sp_fixed = chronological_split(ds.time, tuple(ctx.cfg["fractions"])) if name == "ieee" else None
        if name == "ieee":
            with timer("ieee data-source variability"):
                df = pd.DataFrame({c: ds.X[c] for c in IEEE_VARIABILITY_COLS if c in ds.X.columns})
                df["identity_available"] = ds.meta["has_identity"].astype(int)
                df["isFraud"] = ds.y
                # 30-day batches; quick mode covers only a few weeks, so it falls back to 7-day batches
                span_days = (ds.time.max() - ds.time.min()) / 86400
                bdays = 30 if span_days >= 90 else 7
                df["batch_30d"] = (ds.time // (bdays * 86400)).astype(int)
                summ, M = AN.batch_variability(df, "batch_30d", [c for c in df.columns if c != "batch_30d"])
                summ.to_csv(out_dir / "ieee_batch_variability.csv", index=False)
                M.to_csv(out_dir / "ieee_batch_js_matrix.csv")
                g = df.groupby("batch_30d").agg(n=("isFraud", "size"), fraud_rate=("isFraud", "mean"),
                                                identity_coverage=("identity_available", "mean"))
                g.to_csv(out_dir / "ieee_batch_profile.csv")
                del df
            single.append({"seed": 0, **AN.single_feature_baseline(ds.X, ds.y, sp_fixed["val_cal"], sp_fixed["test"])})
        for seed in seeds:
            set_seed(seed)
            sp = sp_fixed if sp_fixed is not None else group_stratified_split(ds.y, ds.groups, seed)
            with timer(f"xai/audit {name} seed {seed}"):
                o = run_fusion_experiment(ds, sp, seed, ctx.cfg, keep_preds=True, run_scenarios=False)
            o["seed"] = seed
            base = _baseline_name(ctx, name, seed, o)
            rows = pd.DataFrame(o["rows"]).set_index("method")
            consist.append({"seed": seed, "baseline": base, "auprc_EGJ": rows.loc["EG-J", "auprc"],
                            "auprc_baseline": rows.loc[base, "auprc"]})
            keep = {"EG-J": o["preds"]["EG-J"], base: o["preds"][base]}
            np.savez_compressed(out_dir / f"preds_{name}_seed{seed}.npz", y_test=o["y_test"], y_val=o["y_val"],
                                test_idx=o["test_idx"], val_idx=o["val_idx"],
                                **{"test__" + k: v for k, v in keep.items()},
                                **{"val__" + k: o["preds_val"][k] for k in keep})
            # F. deletion faithfulness  /  G. rule surrogate
            f = _faithfulness(o, names, seed)
            faith.append({"seed": seed, **f})
            fid, rules = _surrogate(o, names, seed)
            surr.append({"seed": seed, **fid})
            if seed == ctx.cfg["seeds"][0]:
                save_json(rules, out_dir / f"rules_{name}_seed{seed}.json")
            # H. novelty strata
            te = o["test_idx"]
            ref = np.concatenate([sp["train"], sp["val_fit"], sp["val_cal"]])
            if name == "uci":
                mask, lab = AN.hamming_nn_mask(ds.X, ref, te, 1), ("near_duplicate_h<=1", "novel")
            elif name == "sms":
                mask, lab = AN.text_nn_mask(ds.X["text"], ref, te, 0.9), ("near_duplicate_cos>=0.9", "novel")
            else:
                mask, lab = AN.seen_entity_mask(ds.X, IEEE_ENTITY, ref, te), ("card_entity_seen", "card_entity_new")
            for r in AN.stratified_metrics(o["y_test"], keep, mask, *lab):
                strat.append({"seed": seed, **r})
            # I. single-feature sanity baseline (selected on val_cal)
            if name == "uci":
                single.append({"seed": seed, **AN.single_feature_baseline(ds.X, ds.y, sp["val_cal"], te)})
            if name == "sms" and seed == ctx.cfg["seeds"][0]:
                single.append({"seed": seed, **AN.single_feature_baseline(ds.X.drop(columns=["text"]), ds.y,
                                                                          sp["val_cal"], te)})
            # C/D. recalibration and drift (chronological data only)
            if name == "ieee":
                t_te = ds.time[te]
                for meth, s_te in keep.items():
                    rdf, cal = AN.recalibration_experiment(t_te, o["y_test"], s_te, o["y_val"], o["preds_val"][meth],
                                                           alphas=(0.01, 0.001), budgets=(100, 200, 500, 1000, 2000, 5000),
                                                           seed=seed)
                    rdf["seed"], rdf["model"] = seed, meth
                    recal.append(rdf)
                    recal_cal.append({"seed": seed, "model": meth, **cal})
                    ddf, dsum = AN.drift_monitor(t_te, o["y_test"], s_te, o["y_val"], o["preds_val"][meth], 0.01, 10)
                    ddf["seed"], ddf["model"] = seed, meth
                    drift.append(ddf)
                    drift_s.append({"seed": seed, "model": meth, **dsum})
            for k in list(o):
                if k not in ("rows", "seed"):
                    o.pop(k, None)
            del o
            release_memory()
            print(f"  [{name}] seed {seed} analyses done, RSS {rss_gb():.2f} GB", flush=True)
            # checkpoint after every seed
            save_json(faith, out_dir / f"faithfulness_{name}.json")
            save_json(surr, out_dir / f"surrogate_{name}.json")
            pd.DataFrame(strat).to_csv(out_dir / f"novelty_strata_{name}.csv", index=False)
            pd.DataFrame(single).to_csv(out_dir / f"single_feature_{name}.csv", index=False)
            pd.DataFrame(consist).to_csv(out_dir / f"consistency_{name}.csv", index=False)
            if recal:
                pd.concat(recal).to_csv(out_dir / f"recalibration_{name}.csv", index=False)
                pd.DataFrame(recal_cal).to_csv(out_dir / f"prior_shift_{name}.csv", index=False)
                pd.concat(drift).to_csv(out_dir / f"drift_{name}.csv", index=False)
                save_json(drift_s, out_dir / f"drift_summary_{name}.json")
        del ds
        gc.collect(); release_memory()


def _time_for(ctx, name, test_idx):
    if name == "ulb":
        t = pd.read_csv(D.find_file(ctx.data_dir, ["creditcard.csv"]), usecols=["Time"])["Time"].values
    else:
        path = D.find_file(ctx.data_dir, ["PS_20174392719_1491204439457_log.csv"])
        t = pd.read_csv(path, usecols=["step"], dtype={"step": np.int16})["step"].values
    return t[test_idx]


def step_operational(ctx):
    out_dir = _extra(ctx)
    # A. operating points with Wilson CIs (seed 0 predictions of every dataset; IEEE: all seeds)
    op = []
    for name in ("uci", "sms", "ieee", "ulb", "paysim"):
        f = ctx.res / f"preds_{name}.npz"
        if not f.exists():
            continue
        d = np.load(f, allow_pickle=True)
        methods = [k[6:] for k in d.files if k.startswith("test__")]
        st = ctx.res / f"stats_{name}_seed0.json"
        base = json.load(open(st, encoding="utf-8"))["strongest_baseline_by_val_auprc"] if st.exists() else None
        if base is None:  # ULB / PaySim: best concat model by validation AUPRC
            from sklearn.metrics import average_precision_score
            base = max(methods, key=lambda m: average_precision_score(d["y_val"], d["val__" + m]))
        for m in [x for x in ("EG-J", base) if x in methods]:
            for r in AN.operating_points(d["y_val"], d["val__" + m], d["y_test"], d["test__" + m]):
                op.append({"dataset": name, "seed": 0, "model": m, **r})
    for f in sorted(out_dir.glob("preds_ieee_seed*.npz")):
        d = np.load(f)
        seed = int(f.stem.split("seed")[-1])
        if seed == 0:
            continue
        for m in [k[6:] for k in d.files if k.startswith("test__")]:
            for r in AN.operating_points(d["y_val"], d["val__" + m], d["y_test"], d["test__" + m]):
                op.append({"dataset": "ieee", "seed": seed, "model": m, **r})
    pd.DataFrame(op).to_csv(out_dir / "operating_points.csv", index=False)

    # B. Holm adjustment over every paired comparison (datasets x seeds x {AUPRC, AUROC})
    hp = []
    for f in sorted(ctx.res.glob("stats_*_seed*.json")):
        s = json.load(open(f, encoding="utf-8"))
        ds_name = f.stem.split("_")[1]
        for metric in ("auprc", "auroc"):
            hp.append({"dataset": ds_name, "seed": s["seed"], "metric": metric,
                       "baseline": s["strongest_baseline_by_val_auprc"], "delta": s[metric]["delta"],
                       "ci_low": s[metric]["ci_low"], "ci_high": s[metric]["ci_high"], "p_raw": s[metric]["p_value"],
                       "n_boot": s[metric]["n_boot"]})
    hp = pd.DataFrame(hp)
    if len(hp):
        # bootstrap p-values are bounded below by 1/(n_boot+1)
        hp["p_floor"] = np.maximum(hp.p_raw, 1.0 / (hp.n_boot + 1))
        hp["p_holm"] = AN.holm(hp.p_floor.values)
        hp["significant_raw_0.05"] = hp.p_raw < 0.05
        hp["significant_holm_0.05"] = hp.p_holm < 0.05
        hp.to_csv(out_dir / "holm_comparisons.csv", index=False)

    # C/D. recalibration and drift for ULB and PaySim (seed-0 predictions, strongest model)
    recal, cal_rows, drift, drift_s, single = [], [], [], [], []
    for name in ("ulb", "paysim"):
        f = ctx.res / f"preds_{name}.npz"
        if not f.exists():
            continue
        d = np.load(f, allow_pickle=True)
        from sklearn.metrics import average_precision_score
        methods = [k[6:] for k in d.files if k.startswith("test__")]
        best = max(methods, key=lambda m: average_precision_score(d["y_val"], d["val__" + m]))
        te = np.load(ctx.root / "data" / "processed" / f"{name}_seed0_test_idx.npy")
        t_te = _time_for(ctx, name, te)
        # validation predictions of tabular models cover val_fit + val_cal (see run_tabular_baselines)
        rdf, cal = AN.recalibration_experiment(t_te, d["y_test"], d["test__" + best], d["y_val"], d["val__" + best],
                                               alphas=(0.01, 0.001), budgets=(100, 200, 500, 1000, 2000, 5000))
        rdf["dataset"], rdf["model"] = name, best
        recal.append(rdf)
        cal_rows.append({"dataset": name, "model": best, **cal})
        ddf, dsum = AN.drift_monitor(t_te, d["y_test"], d["test__" + best], d["y_val"], d["val__" + best], 0.01, 10)
        ddf["dataset"], ddf["model"] = name, best
        drift.append(ddf)
        drift_s.append({"dataset": name, "model": best, **dsum})
    if recal:
        pd.concat(recal).to_csv(out_dir / "recalibration_tx.csv", index=False)
        pd.DataFrame(cal_rows).to_csv(out_dir / "prior_shift_tx.csv", index=False)
        pd.concat(drift).to_csv(out_dir / "drift_tx.csv", index=False)
        save_json(drift_s, out_dir / "drift_summary_tx.json")

    # I. single-feature sanity baselines for ULB and PaySim (fixed chronological split)
    for name in ("ulb", "paysim"):
        ds = D.load_ulb(ctx.data_dir) if name == "ulb" else D.load_paysim(
            ctx.data_dir, sample_frac=0.05 if ctx.quick else None)
        sp = chronological_split(ds.time, tuple(ctx.cfg["fractions"]))
        vsel = np.concatenate([sp["val_fit"], sp["val_cal"]])
        single.append({"dataset": name, **AN.single_feature_baseline(ds.X, ds.y, vsel, sp["test"])})
        del ds; gc.collect(); release_memory()
    pd.DataFrame(single).to_csv(out_dir / "single_feature_tx.csv", index=False)


# ----------------------------------------------------------------------------- figures
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]  # fixed categorical order
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=7)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def step_revision_figures(ctx):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ex, fig_dir = _extra(ctx), ctx.fig

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(fig_dir / f"{name}.pdf")
        fig.savefig(fig_dir / f"{name}.png", dpi=300)
        plt.close(fig)

    # 1. re-thresholding: realised FPR and violation rate vs label budget (alpha = 1%)
    parts = []
    if (ex / "recalibration_ieee.csv").exists():
        d = pd.read_csv(ex / "recalibration_ieee.csv"); d["dataset"] = "IEEE-CIS"; parts.append(d[d.model == "EG-J"])
    if (ex / "recalibration_tx.csv").exists():
        d = pd.read_csv(ex / "recalibration_tx.csv"); d["dataset"] = d.dataset.map({"ulb": "ULB", "paysim": "PaySim"}); parts.append(d)
    if parts:
        rc = pd.concat(parts)
        rc = rc[rc.alpha == 0.01]
        dss = [x for x in ("IEEE-CIS", "ULB", "PaySim") if x in set(rc.dataset)]
        fig, axes = plt.subplots(2, len(dss), figsize=(2.4 * len(dss), 3.6), squeeze=False)
        for j, dsn in enumerate(dss):
            q = rc[rc.dataset == dsn]
            g = q.groupby(["method", "budget"])[["fpr_mean", "violation_rate"]].mean().reset_index()
            fz = g[g.method == "frozen_validation"].fpr_mean.iloc[0]
            for k, (meth, lab, ls, ms) in enumerate((("conformal", "split-conformal", "-", 5),
                                                     ("empirical_quantile", "empirical quantile (identical at 1%)", "--", 2.5))):
                s = g[g.method == meth]
                axes[0, j].plot(s.budget, 100 * s.fpr_mean, marker="o", ms=ms, lw=1.5, ls=ls, color=PAL[k], label=lab)
                axes[1, j].plot(s.budget, s.violation_rate, marker="o", ms=ms, lw=1.5, ls=ls, color=PAL[k], label=lab)
            axes[0, j].axhline(1.0, color=INK2, lw=0.8, ls="--")
            axes[0, j].axhline(100 * fz, color=PAL[3], lw=1.2, label="frozen (validation)")
            axes[0, j].set_title(dsn, fontsize=8, color=INK)
            for i in (0, 1):
                axes[i, j].set_xscale("log"); _style(axes[i, j])
            axes[1, j].set_xlabel("confirmed legitimate cases $n$", fontsize=7)
            axes[1, j].set_ylim(-0.03, 1.03)
        axes[0, 0].set_ylabel("realised FPR (%)", fontsize=7)
        axes[1, 0].set_ylabel("P(FPR > 1%)", fontsize=7)
        axes[0, 0].legend(fontsize=6, frameon=False)
        save(fig, "recal_budget")

    # 2. drift windows (seed 0 IEEE EG-J; ULB; PaySim): small multiples, one measure per row
    parts = []
    if (ex / "drift_ieee.csv").exists():
        d = pd.read_csv(ex / "drift_ieee.csv"); parts.append(d[(d.model == "EG-J") & (d.seed == d.seed.min())].assign(dataset="IEEE-CIS"))
    if (ex / "drift_tx.csv").exists():
        d = pd.read_csv(ex / "drift_tx.csv"); parts.append(d.assign(dataset=d.dataset.map({"ulb": "ULB", "paysim": "PaySim"})))
    if parts:
        dw = pd.concat(parts)
        dss = [x for x in ("IEEE-CIS", "ULB", "PaySim") if x in set(dw.dataset)]
        rows = [("psi_score", "score PSI"), ("fpr", "realised FPR (%)"), ("recall", "recall"), ("prevalence", "prevalence (%)")]
        fig, axes = plt.subplots(len(rows), len(dss), figsize=(2.4 * len(dss), 5.2), squeeze=False, sharex=True)
        for j, dsn in enumerate(dss):
            q = dw[dw.dataset == dsn].sort_values("window")
            for i, (c, lab) in enumerate(rows):
                v = q[c] * (100 if c in ("fpr", "prevalence") else 1)
                axes[i, j].bar(q.window, v, width=0.7, color=PAL[0] if c != "fpr" else PAL[1])
                if c == "psi_score" and v.isna().all():
                    axes[i, j].text(0.5, 0.5, "PSI undefined:\nscores concentrated at 0", ha="center", va="center",
                                    transform=axes[i, j].transAxes, fontsize=7, color=INK2)
                    axes[i, j].set_yticks([])
                if c == "fpr":
                    axes[i, j].axhline(1.0, color=INK2, lw=0.8, ls="--")
                _style(axes[i, j])
                if j == 0:
                    axes[i, j].set_ylabel(lab, fontsize=7)
            axes[0, j].set_title(dsn, fontsize=8, color=INK)
            axes[-1, j].set_xlabel("test window (time order)", fontsize=7)
        save(fig, "drift_windows")

    # 3. IEEE data-source variability between 30-day batches
    if (ex / "ieee_batch_js_matrix.csv").exists():
        M = pd.read_csv(ex / "ieee_batch_js_matrix.csv", index_col=0)
        bv = pd.read_csv(ex / "ieee_batch_variability.csv")
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), gridspec_kw={"width_ratios": [1, 1.3]})
        im = axes[0].imshow(M.values, cmap="Blues", vmin=0)
        axes[0].set_xticks(range(len(M))); axes[0].set_yticks(range(len(M)))
        axes[0].set_xticklabels(M.columns, fontsize=7); axes[0].set_yticklabels(M.index, fontsize=7)
        axes[0].set_xlabel("30-day batch", fontsize=7); axes[0].set_ylabel("30-day batch", fontsize=7)
        axes[0].set_title("mean JS distance between batches", fontsize=8)
        fig.colorbar(im, ax=axes[0], fraction=0.046)
        b = bv.sort_values("mean_pairwise_js")
        axes[1].barh(b.column, b.mean_pairwise_js, color=PAL[0], height=0.7)
        axes[1].set_xlabel("mean pairwise JS distance", fontsize=7)
        axes[1].tick_params(labelsize=6); _style(axes[1]); axes[1].grid(axis="x", color=GRID, lw=0.6); axes[1].grid(axis="y", visible=False)
        save(fig, "ieee_variability")

    # 4. faithfulness: top-1 agreement per explainer
    rows_ = []
    for name, lab in (("uci", "UCI"), ("sms", "SMS"), ("ieee", "IEEE-CIS")):
        f = ex / f"faithfulness_{name}.json"
        if f.exists():
            F = json.load(open(f, encoding="utf-8"))
            for k in ("modality_shapley", "gate_contribution", "raw_encoder_logit", "random"):
                v = [x[k]["top1_agreement_with_true_effect"] for x in F]
                rows_.append({"dataset": lab, "explainer": k, "m": np.mean(v), "s": np.std(v, ddof=1) if len(v) > 1 else 0})
    if rows_:
        fa = pd.DataFrame(rows_)
        labs = {"modality_shapley": "modality Shapley", "gate_contribution": "gate contribution",
                "raw_encoder_logit": "raw encoder logit", "random": "random"}
        dss = list(dict.fromkeys(fa.dataset))
        fig, ax = plt.subplots(figsize=(3.5, 2.4))
        w = 0.2
        for k, ex_ in enumerate(labs):
            q = fa[fa.explainer == ex_].set_index("dataset").reindex(dss)
            ax.bar(np.arange(len(dss)) + (k - 1.5) * w, q.m, width=w * 0.9, yerr=q.s, color=PAL[k],
                   label=labs[ex_], error_kw={"lw": 0.6, "capsize": 1.5})
        ax.set_xticks(range(len(dss))); ax.set_xticklabels(dss, fontsize=7)
        ax.set_ylabel("top-1 agreement with deletion effect", fontsize=7); ax.set_ylim(0, 1)
        _style(ax); ax.legend(fontsize=6, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.25))
        save(fig, "faithfulness")

    # 5. operating points: realised FPR with Wilson CI vs target
    if (ex / "operating_points.csv").exists():
        op = pd.read_csv(ex / "operating_points.csv")
        op = op[(op.seed == 0) & (op.alpha == 0.01)]
        lab = {"uci": "UCI", "sms": "SMS", "ieee": "IEEE-CIS", "ulb": "ULB", "paysim": "PaySim"}
        op = op.assign(name=op.dataset.map(lab) + "\n" + op.model.str.replace("concat:", ""))
        fig, ax = plt.subplots(figsize=(3.5, 2.4))
        x = np.arange(len(op))
        ax.errorbar(x, 100 * op.fpr, yerr=[100 * (op.fpr - op.fpr_lo), 100 * (op.fpr_hi - op.fpr)], fmt="o", ms=4,
                    color=PAL[0], ecolor=PAL[0], elinewidth=1, capsize=2)
        ax.axhline(1.0, color=INK2, lw=0.8, ls="--")
        ax.set_xticks(x); ax.set_xticklabels(op.name, fontsize=5.5)
        ax.set_ylabel("realised test FPR (%) [95% CI]", fontsize=7); ax.set_yscale("log")
        _style(ax)
        save(fig, "operating_points")
