"""Generate every table (CSV + LaTeX) and every number quoted in the manuscript from the
result files. The manuscript only \\input{}s these files, so no number is typed by hand."""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from phishcard.report import latex_escape, summarize, to_latex_table  # noqa: E402

RES, OUT = ROOT / "results", ROOT / "paper" / "generated"
TAB = ROOT / "results" / "tables"
OUT.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)
MAIN = ["auroc", "auprc", "f1", "mcc", "recall_at_valfpr_0p01", "ece"]
NAMES = {"uci_phishing": "UCI-Phish", "sms_spam": "SMS", "ieee_cis": "IEEE-CIS", "ulb_ccfraud": "ULB",
         "paysim": "PaySim", "paysim_with_post_event": "PaySim+post-event"}
macros = {}


def mac(name, value, fmt="{:.3f}"):
    macros[name] = fmt.format(value) if isinstance(value, (float, np.floating)) else str(value)


def load(name):
    p = RES / f"rows_{name}.csv"
    return pd.read_csv(p) if p.exists() else None


def rename(df):
    df = df.copy()
    df["dataset"] = df["dataset"].map(lambda d: NAMES.get(d, d))
    return df


def fit_col(tex):
    """Scale a single-column table to the column width so it never overflows."""
    i = tex.index(r"\begin{tabular}"); j = tex.rindex(r"\end{tabular}") + len(r"\end{tabular}")
    return tex[:i] + r"\resizebox{\linewidth}{!}{" + tex[i:j] + "}" + tex[j:]


def save(df, stem, metrics, caption, label, digits=3):
    df.to_csv(TAB / f"{stem}.csv", index=False)
    to_latex_table(df, metrics, OUT / f"{stem}.tex", caption, label, digits)


# ---------------------------------------------------------------- T1 datasets
au = json.load(open(RES / "audit_uci.json", encoding="utf-8")); asms = json.load(open(RES / "audit_sms.json", encoding="utf-8"))
atx = json.load(open(RES / "audit_tx.json", encoding="utf-8"))
t1 = pd.DataFrame([
    ["UCI Phishing Websites", au["shape"][0], au["positives(phishing)"], au["prevalence"], "duplicate-aware stratified (5 seeds)", "4 evidence groups"],
    ["SMS Spam Collection", asms["n"], asms["spam"], asms["spam"] / asms["n"], "duplicate-aware stratified (5 seeds)", "3 views"],
    ["ULB credit card", atx["ulb"]["shape"][0], atx["ulb"]["frauds"], atx["ulb"]["prevalence"], "chronological (Time)", "1"],
    ["IEEE-CIS (train, joined)", atx["ieee"]["shape_after_join"][0], atx["ieee"]["frauds"], atx["ieee"]["prevalence"], "chronological (TransactionDT)", "3 (identity optional)"],
    ["PaySim (simulated)", atx["paysim"]["rows"], atx["paysim"]["frauds"], atx["paysim"]["prevalence"], "chronological (step)", "1"]],
    columns=["Dataset", "Rows", "Positives", "Prevalence", "Split protocol", "Modalities"])
t1.to_csv(TAB / "t1_datasets.csv", index=False)
SRC = {"UCI Phishing Websites": (r"\citet{uci_phishing}; \citet{mohammad2012assessment}", r"DOI 10.24432/C51W2X; CC BY 4.0"),
       "SMS Spam Collection": (r"\citet{uci_sms}; \citet{almeida2011sms}", r"DOI 10.24432/C5CC84"),
       "ULB credit card": (r"\citet{ulb_kaggle}; \citet{dalpozzolo2015calibrating}", r"Kaggle mlg-ulb/creditcardfraud; DbCL v1.0"),
       "IEEE-CIS (train, joined)": (r"\citet{ieee_cis_kaggle}", r"Kaggle competition data (labelled train files only)"),
       "PaySim (simulated)": (r"\citet{paysim_kaggle}; \citet{lopezrojas2016paysim}", r"Kaggle ealaxi/paysim1")}
lines = [r"\begin{table*}[t]", r"\centering",
         r"\caption{Public datasets used. Row counts, labels and prevalence were computed from the local files; the SHA-256 and MD5 of every file are listed in the released manifest (\texttt{manifests/raw\_manifest.csv}).}",
         r"\label{tab:datasets}", r"\footnotesize", r"\begin{tabular}{p{2.6cm}p{3.3cm}p{3.2cm}rrrp{2.6cm}}", r"\toprule",
         r"Dataset & Source & Identifier / licence & Rows & Positives & Prevalence & Split protocol \\", r"\midrule"]
for _, r in t1.iterrows():
    src, ident = SRC[r.Dataset]
    lines.append(f"{latex_escape(r.Dataset)} & {src} & {ident} & {r.Rows:,} & {r.Positives:,} & {r.Prevalence:.4f} & {latex_escape(r['Split protocol'])} \\\\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
(OUT / "t1_datasets.tex").write_text("\n".join(lines), encoding="utf-8")
mac("uciRows", f"{au['shape'][0]:,}"); mac("uciDupRows", f"{au['duplicates']['n_duplicate_rows']:,}")
mac("uciDupFrac", f"{100 * au['duplicates']['n_duplicate_rows'] / au['shape'][0]:.1f}")
mac("uciConflictGroups", au["duplicates"]["n_groups_with_conflicting_labels"])
mac("uciConflictRows", au["duplicates"]["n_rows_in_conflicting_groups"])
mac("oldRows", au["old_arff"]["shape"][0]); mac("oldDiffFeat", au["old_arff"]["n_features_with_different_value_sets"])
mac("smsDupRows", asms["duplicates_normalised_text"]["n_duplicate_rows"]); mac("smsFin", asms["messages_with_financial_terms"])
mac("smsSpamFin", asms["spam_with_financial_terms"])
mac("ieeeIdCov", f"{100 * atx['ieee']['identity_coverage']:.1f}"); mac("ieeeRows", f"{atx['ieee']['shape_after_join'][0]:,}")
mac("ieeePrev", f"{100 * atx['ieee']['prevalence']:.2f}"); mac("ulbPrev", f"{100 * atx['ulb']['prevalence']:.3f}")
mac("paysimPrev", f"{100 * atx['paysim']['prevalence']:.3f}"); mac("paysimFlagged", atx["paysim"]["isFlaggedFraud_sum"])
mac("ulbDupRows", atx["ulb"]["exact_duplicate_rows"])
mac("paysimFraudEmptied", f"{100 * atx['paysim']['frac_fraud_orig_balance_emptied']:.1f}")
mac("paysimLegitEmptied", f"{100 * atx['paysim']['frac_legit_orig_balance_emptied']:.1f}")

# ---------------------------------------------------------------- T2 main + T3 ablations
SHOW = ["concat:lr", "concat:rf", "concat:hgb", "concat:hgb-moddrop", "concat:tfidf_word+char_lr",
        "late-average", "stacking", "EG", "EG-J"]
ABL = ["stacking", "EG-no-gate", "EG-no-reliability", "EG-no-calibration", "EG", "EG-J-no-calibration", "EG-J"]
fus = [d for d in (load("uci"), load("sms"), load("ieee")) if d is not None]
allf = pd.concat(fus, ignore_index=True)
m = summarize(rename(allf), MAIN + ["brier", "latency_ms_per_1k", "size_mb", "val_auprc"])
order = {k: i for i, k in enumerate(["UCI-Phish", "SMS", "IEEE-CIS"])}
m = m.sort_values(["dataset", "method"], key=lambda s: s.map(order) if s.name == "dataset" else s)
t2 = m[m.method.isin(SHOW)].copy()
t2["method"] = pd.Categorical(t2.method, SHOW, ordered=True); t2 = t2.sort_values(["dataset", "method"], key=lambda s: s.map(order) if s.name == "dataset" else s)
save(t2, "t2_main", MAIN, "Test results (mean $\\pm$ s.d. over 5 seeds; thresholds from validation). recall@1\\%: recall at the threshold giving 1\\% FPR on validation.", "tab:main")
t3 = m[m.method.isin(ABL)].copy()
t3["method"] = pd.Categorical(t3.method, ABL, ordered=True); t3 = t3.sort_values(["dataset", "method"], key=lambda s: s.map(order) if s.name == "dataset" else s)
save(t3, "t3_ablation", ["auprc", "auroc", "brier", "ece"], "Ablations of the evidence-gated fusion (natural evidence availability).", "tab:ablation")
for ds in ("UCI-Phish", "SMS", "IEEE-CIS"):
    k = ds.replace("-", "").replace("Phish", "")
    sub = m[m.dataset == ds].set_index("method")
    for meth in ("EG-J", "EG", "stacking", "concat:hgb", "concat:hgb-moddrop", "concat:tfidf_word+char_lr", "late-average"):
        if meth in sub.index:
            tag = meth.replace(":", "").replace("-", "").replace("+", "").replace("_", "")
            mac(f"{k}{tag}Auprc", sub.loc[meth, "auprc"]); mac(f"{k}{tag}Auroc", sub.loc[meth, "auroc"])
            mac(f"{k}{tag}Ece", sub.loc[meth, "ece"], "{:.4f}"); mac(f"{k}{tag}Rec", sub.loc[meth, "recall_at_valfpr_0p01"])
            mac(f"{k}{tag}AuprcSd", sub.loc[meth, "auprc_sd"])
            if pd.notna(sub.loc[meth, "latency_ms_per_1k"]):
                mac(f"{k}{tag}Lat", sub.loc[meth, "latency_ms_per_1k"], "{:.0f}")

# ---------------------------------------------------------------- T4 scenarios
sc_rows = []
for name in ("uci", "ieee", "sms"):
    p = RES / f"scenarios_{name}.csv"
    if p.exists():
        sc_rows.append(pd.read_csv(p))
sc = rename(pd.concat(sc_rows, ignore_index=True))
SC_M = ["concat:hgb", "concat:hgb-moddrop", "late-average", "stacking", "EG", "EG-J"]
sc = sc[sc.method.isin(SC_M)]
piv = sc.groupby(["dataset", "scenario", "method"])["auprc"].mean().unstack("method")[[c for c in SC_M if c in sc.method.unique()]]
piv.to_csv(TAB / "t4_scenarios.csv")
keep_sc = lambda s: s.startswith("only:") or s.startswith("drop:") or s.startswith("random")
lines = [r"\begin{table*}[t]", r"\centering",
         r"\caption{Test AUPRC under missing-evidence scenarios (mean over 5 seeds). \emph{only:m} keeps one evidence group; \emph{drop:m} removes one; \emph{random} drops each available group with $p=0.3$. Best per row in bold.}",
         r"\label{tab:scenarios}", r"\footnotesize", r"\begin{tabular}{ll" + "c" * piv.shape[1] + "}", r"\toprule",
         "Dataset & Scenario & " + " & ".join(latex_escape(c) for c in piv.columns) + r" \\", r"\midrule"]
for ds in ["UCI-Phish", "IEEE-CIS", "SMS"]:
    if ds not in piv.index.get_level_values(0):
        continue
    sub = piv.loc[ds]
    first = True
    for scen, row in sub.iterrows():
        if not keep_sc(scen):
            continue
        b = np.nanmax(row.values)
        cells = [("\\textbf{%.3f}" % v if np.isclose(v, b) else "%.3f" % v) if pd.notna(v) else "--" for v in row.values]
        lines.append((ds if first else "") + " & " + latex_escape(scen) + " & " + " & ".join(cells) + r" \\")
        first = False
    lines.append(r"\midrule")
lines[-1] = r"\bottomrule"
lines += [r"\end{tabular}", r"\end{table*}"]
(OUT / "t4_scenarios.tex").write_text("\n".join(lines), encoding="utf-8")
# win counts EG-J vs concat:hgb and vs stacking across scenarios
for ds in ("UCI-Phish", "IEEE-CIS"):
    if ds in piv.index.get_level_values(0):
        sub = piv.loc[ds]
        sub = sub[[keep_sc(s) for s in sub.index]]
        k = ds.replace("-", "").replace("Phish", "")
        mac(f"{k}ScenN", len(sub))
        mac(f"{k}ScenWinVsHgb", int((sub["EG-J"] > sub["concat:hgb"]).sum()))
        mac(f"{k}ScenWinVsMod", int((sub["EG-J"] > sub["concat:hgb-moddrop"]).sum()))
        mac(f"{k}ScenWinVsStack", int((sub["EG-J"] > sub["stacking"]).sum()))
        if "random_drop_p0.3" in sub.index:
            r = sub.loc["random_drop_p0.3"]
            for meth in ("EG-J", "concat:hgb", "concat:hgb-moddrop", "stacking"):
                mac(f"{k}Rand{meth.replace(':', '').replace('-', '')}", r[meth])

# ---------------------------------------------------------------- T5 statistics
srows = []
for name, lab in (("uci", "UCI-Phish"), ("sms", "SMS"), ("ieee", "IEEE-CIS")):
    files = sorted(glob.glob(str(RES / f"stats_{name}_seed*.json")))
    for f in files:
        s = json.load(open(f, encoding="utf-8"))
        srows.append({"dataset": lab, "seed": s["seed"], "baseline": s["strongest_baseline_by_val_auprc"],
                      "delta_auprc": s["auprc"]["delta"], "ci_low": s["auprc"]["ci_low"], "ci_high": s["auprc"]["ci_high"],
                      "p_auprc": s["auprc"]["p_value"], "delta_auroc": s["auroc"]["delta"], "p_auroc": s["auroc"]["p_value"]})
st = pd.DataFrame(srows)
st.to_csv(TAB / "t5_stats_per_seed.csv", index=False)
lines = [r"\begin{table}[t]", r"\centering",
         r"\caption{Paired stratified bootstrap (1{,}000 resamples) of EG-J against the strongest baseline, selected per seed by \emph{validation} AUPRC. $\Delta$ = EG-J minus baseline on the test set.}",
         r"\label{tab:stats}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{llcccc}", r"\toprule",
         r"Data & Seed & Baseline & $\Delta$AUPRC [95\% CI] & $p$ & $\Delta$AUROC \\", r"\midrule"]
for _, r in st.iterrows():
    lines.append(f"{r.dataset} & {r.seed} & {latex_escape(r.baseline)} & {r.delta_auprc:+.4f} [{r.ci_low:+.4f}, {r.ci_high:+.4f}] & {r.p_auprc:.3f} & {r.delta_auroc:+.4f} \\\\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(OUT / "t5_stats.tex").write_text(fit_col("\n".join(lines)), encoding="utf-8")
for lab in st.dataset.unique():
    s = st[st.dataset == lab]
    k = lab.replace("-", "").replace("Phish", "")
    mac(f"{k}StatSigPos", int(((s.ci_low > 0)).sum())); mac(f"{k}StatSigNeg", int(((s.ci_high < 0)).sum()))
    mac(f"{k}StatAurocPos", int(((s.delta_auroc > 0) & (s.p_auroc < 0.05)).sum()))
    mac(f"{k}StatAurocNeg", int(((s.delta_auroc < 0) & (s.p_auroc < 0.05)).sum()))
    mac(f"{k}StatMeanDeltaAuroc", s.delta_auroc.mean(), "{:+.4f}")
    mac(f"{k}StatNSeeds", len(s))
    mac(f"{k}StatNull", int(((s.ci_low <= 0) & (s.ci_high >= 0)).sum())); mac(f"{k}StatMeanDelta", s.delta_auprc.mean(), "{:+.4f}")
    mac(f"{k}StatBase", latex_escape(s.baseline.mode().iloc[0]))

# ---------------------------------------------------------------- T6 transactions
tx = [d for d in (load("ulb"), load("paysim")) if d is not None]
t6 = summarize(rename(pd.concat(tx, ignore_index=True)), MAIN + ["fit_seconds", "latency_ms_per_1k"])
save(t6, "t6_transactions", MAIN, "Single-modality transaction fraud baselines (chronological splits; 5 seeds). PaySim is simulated; the post-event row uses balances observed only after execution and is shown solely to quantify leakage.", "tab:tx")
for ds in t6.dataset.unique():
    for _, r in t6[t6.dataset == ds].iterrows():
        k = ds.replace("-", "").replace("+", "").replace("PaySimpostevent", "PaySimPost").replace("PaySim+post-event", "PaySimPost")
        k = "PaySimPost" if "post" in ds else k
        mac(f"{k}{r.method.replace(':', '')}Auprc", r.auprc); mac(f"{k}{r.method.replace(':', '')}Auroc", r.auroc)
        mac(f"{k}{r.method.replace(':', '')}Rec", r.recall_at_valfpr_0p01)

# ---------------------------------------------------------------- T7 duplicate leakage
dl = pd.read_csv(RES / "uci_duplicate_leakage.csv")
g = dl.groupby(["protocol", "method"]).agg(auroc=("auroc", "mean"), auprc=("auprc", "mean"), f1=("f1", "mean"),
                                            f1_sd=("f1", "std"), dup=("test_rows_with_exact_duplicate_in_train", "mean")).reset_index()
g.to_csv(TAB / "t7_dup_leakage.csv", index=False)
lines = [r"\begin{table}[t]", r"\centering", r"\caption{UCI: score inflation from duplicate leakage (5 seeds).}", r"\label{tab:dup}",
         r"\footnotesize", r"\begin{tabular}{llcccc}", r"\toprule", r"Protocol & Model & Dup.\ in train & AUROC & AUPRC & F1 \\", r"\midrule"]
for _, r in g.iterrows():
    lines.append(f"{latex_escape(r.protocol.replace('_', ' '))} & {latex_escape(r.method)} & {100 * r.dup:.1f}\\% & {r.auroc:.4f} & {r.auprc:.4f} & {r.f1:.4f}$\\pm${r.f1_sd:.4f} \\\\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(OUT / "t7_dup.tex").write_text(fit_col("\n".join(lines)), encoding="utf-8")
for _, r in g[g.method == "concat:hgb"].iterrows():
    k = "Rand" if r.protocol.startswith("random") else "Group"
    mac(f"dup{k}F1", r.f1, "{:.4f}"); mac(f"dup{k}Frac", f"{100 * r.dup:.1f}"); mac(f"dup{k}Auprc", r.auprc, "{:.4f}")

# ---------------------------------------------------------------- T8 SMS financial subset, policy, params
p = RES / "sms_financial_subset.csv"
if p.exists():
    f = pd.read_csv(p).groupby("method").mean(numeric_only=True)
    f.to_csv(TAB / "t8_sms_fin.csv")
    for meth in f.index:
        tag = meth.replace(":", "").replace("-", "").replace("+", "").replace("_", "")
        mac(f"smsFin{tag}", f.loc[meth, "auprc_fin_subset"]); mac(f"smsRest{tag}", f.loc[meth, "auprc_rest"])
for name in ("uci", "ieee", "sms"):
    p = RES / f"audit_log_{name}.json"
    if p.exists():
        a = json.load(open(p, encoding="utf-8"))
        for lvl, v in a["policy_stats"].items():
            k = name + lvl.replace("_", "")
            mac(f"pol{k}N", v["n"]); mac(f"pol{k}Rate", v["fraud_or_phish_rate"] if v["fraud_or_phish_rate"] is not None else float("nan"))
for name in ("uci", "ieee", "sms"):
    p = RES / f"audit_log_{name}.json"
    if p.exists():
        gs = json.load(open(p, encoding="utf-8")).get("gate_summary_by_availability_pattern")
        if gs:
            order_m = gs["modalities_order"]
            for pt, v in gs["patterns"].items():
                tag = "All" if set(pt) == {"1"} else "Pat" + "".join("ABCDEFGHIJ"[i] for i, ch in enumerate(pt) if ch == "1")
                mac(f"gate{name}{tag}N", f"{v['n']:,}")
                for mm, g in v["mean_gate"].items():
                    mac(f"gate{name}{tag}{mm.replace('_', '')}", g, "{:.2f}")
for name in ("uci", "ieee"):
    p = RES / f"eg_params_{name}.json"
    if p.exists():
        e = json.load(open(p, encoding="utf-8")).get("egj_params", {})
        for kk, vv in e.get("alpha", {}).items():
            mac(f"alpha{name}{kk.replace('_', '')}", vv)

# ---------------------------------------------------------------- REVISION ANALYSES (results/extra)
EX = RES / "extra"
LAB = {"uci": "UCI-Phish", "sms": "SMS", "ieee": "IEEE-CIS", "ulb": "ULB", "paysim": "PaySim"}
KEY = {"uci": "UCI", "sms": "SMS", "ieee": "IEEE", "ulb": "ULB", "paysim": "PaySim"}


def ci_str(p, lo, hi, d=4):
    return f"{p:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


# T9 operating points with Wilson CIs
if (EX / "operating_points.csv").exists():
    op = pd.read_csv(EX / "operating_points.csv")
    op.to_csv(TAB / "t9_operating_points.csv", index=False)
    rows_ = []
    for (ds, model, a), g in op.groupby(["dataset", "model", "alpha"], sort=False):
        if not (g.seed == 0).any():
            continue  # IEEE-CIS: the validation-selected baseline of seeds 1-4 differs from seed 0
        g0 = g[g.seed == 0].iloc[0]
        rows_.append({"dataset": ds, "model": model, "alpha": a, "budget": g0.val_neg_per_fp_budget,
                      "n_neg": int(g0.n_test_neg), "n_pos": int(g0.n_test_pos),
                      "fpr": g0.fpr, "fpr_lo": g0.fpr_lo, "fpr_hi": g0.fpr_hi,
                      "tpr": g0.tpr, "tpr_lo": g0.tpr_lo, "tpr_hi": g0.tpr_hi,
                      "fpr_seed_mean": g.fpr.mean(), "fpr_seed_sd": g.fpr.std() if len(g) > 1 else float("nan"),
                      "n_seeds": len(g)})
    opt = pd.DataFrame(rows_)
    order_ds = ["uci", "sms", "ieee", "ulb", "paysim"]
    opt["o"] = opt.dataset.map({d: i for i, d in enumerate(order_ds)})
    opt = opt.sort_values(["o", "alpha", "model"], ascending=[True, False, True])
    lines = [r"\begin{table*}[t]", r"\centering",
             r"\caption{Frozen operating points. Thresholds are set on validation at a target FPR $\alpha$; the table reports the number of validation false positives the threshold may admit ($\alpha n_0$), and the realised test FPR and recall with Wilson 95\% intervals (seed 0; for IEEE-CIS the last column gives the realised FPR as mean $\pm$ s.d.\ over 5 seeds).}",
             r"\label{tab:oppoints}", r"\footnotesize", r"\begin{tabular}{llrrrccc}", r"\toprule",
             r"Data & Model & $\alpha$ & $\alpha n_0$ & Test neg./pos. & Realised FPR [95\% CI] & Recall [95\% CI] & FPR over seeds \\", r"\midrule"]
    for _, r in opt.iterrows():
        fs = f"{r.fpr_seed_mean:.4f}$\\pm${r.fpr_seed_sd:.4f}" if r.n_seeds > 1 else "--"
        lines.append(f"{LAB[r.dataset]} & {latex_escape(r.model)} & {100 * r.alpha:g}\\% & {r.budget:.1f} & {r.n_neg:,}/{r.n_pos:,} & "
                     f"{ci_str(r.fpr, r.fpr_lo, r.fpr_hi)} & {ci_str(r.tpr, r.tpr_lo, r.tpr_hi, 3)} & {fs} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (OUT / "t9_operating.tex").write_text(fit_col("\n".join(lines)).replace(r"\resizebox{\linewidth}", r"\resizebox{\textwidth}"), encoding="utf-8")
    for _, r in opt.iterrows():
        k = KEY[r.dataset] + ("EGJ" if r.model == "EG-J" else "Base") + ("A" if r.alpha == 0.01 else "B")
        mac(f"op{k}Fpr", 100 * r.fpr, "{:.2f}"); mac(f"op{k}FprLo", 100 * r.fpr_lo, "{:.2f}"); mac(f"op{k}FprHi", 100 * r.fpr_hi, "{:.2f}")
        mac(f"op{k}Tpr", r.tpr); mac(f"op{k}Budget", r.budget, "{:.1f}"); mac(f"op{k}Ratio", r.fpr / r.alpha, "{:.1f}")
        if r.n_seeds > 1:
            mac(f"op{k}FprSeedMean", 100 * r.fpr_seed_mean, "{:.2f}"); mac(f"op{k}FprSeedSd", 100 * r.fpr_seed_sd, "{:.2f}")

# Holm-adjusted significance
if (EX / "holm_comparisons.csv").exists():
    hp = pd.read_csv(EX / "holm_comparisons.csv")
    hp.to_csv(TAB / "t5b_holm.csv", index=False)
    mac("holmN", len(hp))
    for (ds, metric), g in hp.groupby(["dataset", "metric"]):
        k = KEY[ds] + metric.capitalize()
        mac(f"holm{k}RawPos", int(((g.delta > 0) & g["significant_raw_0.05"]).sum()))
        mac(f"holm{k}HolmPos", int(((g.delta > 0) & g["significant_holm_0.05"]).sum()))
        mac(f"holm{k}RawNeg", int(((g.delta < 0) & g["significant_raw_0.05"]).sum()))
        mac(f"holm{k}HolmNeg", int(((g.delta < 0) & g["significant_holm_0.05"]).sum()))
    mac("holmTotalRaw", int(hp["significant_raw_0.05"].sum())); mac("holmTotalHolm", int(hp["significant_holm_0.05"].sum()))

# T10 recalibration under temporal shift
rec_parts = []
if (EX / "recalibration_ieee.csv").exists():
    r_ = pd.read_csv(EX / "recalibration_ieee.csv"); r_["dataset"] = "ieee"; rec_parts.append(r_)
if (EX / "recalibration_tx.csv").exists():
    r_ = pd.read_csv(EX / "recalibration_tx.csv"); r_["seed"] = 0; rec_parts.append(r_)
if rec_parts:
    rc = pd.concat(rec_parts, ignore_index=True)
    rcs = rc.groupby(["dataset", "model", "alpha", "method", "budget"]).agg(
        fpr=("fpr_mean", "mean"), tpr=("tpr_mean", "mean"), viol=("violation_rate", "mean"),
        noalarm=("no_alarm_rate", "mean"), n_seeds=("seed", "nunique")).reset_index()
    rcs.to_csv(TAB / "t10_recalibration.csv", index=False)
    # keep: IEEE EG-J, ULB best, PaySim best ; alpha 1% ; methods frozen / conformal / empirical ; budgets 200, 1000, 5000
    BUD = [200, 1000, 5000]
    lines = [r"\begin{table*}[t]", r"\centering",
             r"\caption{Label-budgeted re-thresholding under temporal shift (target FPR $\alpha=1\%$). The first 30\% of the time-ordered test block is the recalibration pool, the remaining 70\% the evaluation block. $n$ confirmed legitimate cases are drawn from the pool (200 draws per budget). Viol.: share of draws whose realised FPR exceeds $\alpha$. Frozen: validation threshold. Oracle: threshold set on the evaluation block itself (reference only). IEEE-CIS: mean over 5 seeds.}",
             r"\label{tab:recal}", r"\footnotesize", r"\setlength{\tabcolsep}{3.5pt}",
             r"\begin{tabular}{ll cc cc " + " ".join(["ccc"] * len(BUD)) + "}", r"\toprule",
             r" & & \multicolumn{2}{c}{Frozen} & \multicolumn{2}{c}{Oracle} & " +
             " & ".join([f"\\multicolumn{{3}}{{c}}{{Conformal, $n={b}$}}" for b in BUD]) + r" \\",
             r"Data & Model & FPR & Rec. & FPR & Rec. & " + " & ".join(["FPR & Rec. & Viol."] * len(BUD)) + r" \\", r"\midrule"]
    for ds in ("ieee", "ulb", "paysim"):
        sub = rcs[(rcs.dataset == ds) & (rcs.alpha == 0.01)]
        if ds == "ieee":  # the validation-selected baseline differs between seeds: report EG-J (5 seeds)
            sub = sub[sub.model == "EG-J"]
        for model in sub.model.unique():
            q = sub[sub.model == model].set_index(["method", "budget"])
            fz, orc = q.loc[("frozen_validation", 0)], q.loc[("oracle_eval_block", -1)]
            cells = [f"{100 * fz.fpr:.2f}\\%", f"{fz.tpr:.3f}", f"{100 * orc.fpr:.2f}\\%", f"{orc.tpr:.3f}"]
            for b in BUD:
                if ("conformal", b) in q.index:
                    c = q.loc[("conformal", b)]
                    cells += [f"{100 * c.fpr:.2f}\\%", f"{c.tpr:.3f}", f"{c.viol:.2f}"]
                else:
                    cells += ["--", "--", "--"]
            lines.append(f"{LAB[ds]} & {latex_escape(model)} & " + " & ".join(cells) + r" \\")
            k = KEY[ds] + ("EGJ" if model == "EG-J" else "Base")
            mac(f"rc{k}FrozenFpr", 100 * fz.fpr, "{:.2f}"); mac(f"rc{k}FrozenTpr", fz.tpr)
            mac(f"rc{k}OracleTpr", orc.tpr)
            for b in (100, 200, 500, 1000, 2000, 5000):
                for meth, tag in (("conformal", "Conf"), ("empirical_quantile", "Emp")):
                    if (meth, b) in q.index:
                        c = q.loc[(meth, b)]
                        mac(f"rc{k}{tag}{b}Fpr".replace("0", "Z").replace("1", "O").replace("2", "T").replace("5", "F"), 100 * c.fpr, "{:.2f}")
                        mac(f"rc{k}{tag}{b}Viol".replace("0", "Z").replace("1", "O").replace("2", "T").replace("5", "F"), c.viol, "{:.2f}")
                        mac(f"rc{k}{tag}{b}Tpr".replace("0", "Z").replace("1", "O").replace("2", "T").replace("5", "F"), c.tpr)
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (OUT / "t10_recal.tex").write_text("\n".join(lines), encoding="utf-8")
    for ds in ("ieee", "ulb", "paysim"):
        q = rcs[(rcs.dataset == ds) & (rcs.alpha == 0.001) & (rcs.model == ("EG-J" if ds == "ieee" else "concat:rf"))].set_index(["method", "budget"])
        if len(q):
            k = KEY[ds]
            for b, tag in ((100, "OZZ"), (500, "FZZ"), (1000, "OZZZ")):
                if ("empirical_quantile", b) in q.index:
                    mac(f"rm{k}Emp{tag}Viol", q.loc[("empirical_quantile", b)].viol, "{:.2f}")
                    mac(f"rm{k}Emp{tag}Fpr", 100 * q.loc[("empirical_quantile", b)].fpr, "{:.2f}")
                if ("conformal", b) in q.index:
                    mac(f"rm{k}Conf{tag}Viol", q.loc[("conformal", b)].viol, "{:.2f}")
            mac(f"rm{k}FrozenFpr", 100 * q.loc[("frozen_validation", 0)].fpr, "{:.2f}")
    # 0.1% target: minimum budget for a conformal threshold is 999
    sub = rcs[(rcs.alpha == 0.001) & (rcs.method == "conformal")]
    if len(sub):
        mac("rcMinBudgetMilli", "999")

ps_parts = []
for f, ds in ((EX / "prior_shift_ieee.csv", "ieee"), (EX / "prior_shift_tx.csv", None)):
    if f.exists():
        d = pd.read_csv(f)
        if ds:
            d["dataset"] = ds
        ps_parts.append(d)
if ps_parts:
    ps = pd.concat(ps_parts, ignore_index=True).groupby(["dataset", "model"]).mean(numeric_only=True).reset_index()
    ps.to_csv(TAB / "t11_prior_shift.csv", index=False)
    for _, r in ps.iterrows():
        k = KEY[r.dataset] + ("EGJ" if r.model == "EG-J" else "Base")
        mac(f"ps{k}PriorVal", 100 * r.prior_val, "{:.2f}"); mac(f"ps{k}PriorEm", 100 * r.prior_pool_em, "{:.2f}")
        mac(f"ps{k}PriorTrue", 100 * r.prior_pool_true, "{:.2f}"); mac(f"ps{k}PriorEval", 100 * r.prior_eval_true, "{:.2f}")
        mac(f"ps{k}EceFrozen", r.ece_eval_frozen, "{:.4f}"); mac(f"ps{k}EceEm", r.ece_eval_em, "{:.4f}")
        mac(f"ps{k}BrierFrozen", r.brier_eval_frozen, "{:.5f}"); mac(f"ps{k}BrierEm", r.brier_eval_em, "{:.5f}")

# drift monitoring
dsum = []
if (EX / "drift_summary_ieee.json").exists():
    for d in json.load(open(EX / "drift_summary_ieee.json", encoding="utf-8")):
        d["dataset"] = "ieee"; dsum.append(d)
if (EX / "drift_summary_tx.json").exists():
    for d in json.load(open(EX / "drift_summary_tx.json", encoding="utf-8")):
        d["seed"] = 0; dsum.append(d)
if dsum:
    rows_ = []
    for d in dsum:
        for sig in ("psi_score", "alarm_rate"):
            for o in ("fpr", "recall", "auprc"):
                kk = f"spearman_{sig}_vs_{o}"
                if kk in d:
                    rows_.append({"dataset": d["dataset"], "model": d["model"], "seed": d["seed"], "signal": sig,
                                  "outcome": o, "rho": d[kk]["rho"], "p": d[kk]["p"]})
    dr = pd.DataFrame(rows_)
    dr.to_csv(TAB / "t12_drift_correlations.csv", index=False)
    g = dr.groupby(["dataset", "model", "signal", "outcome"]).agg(rho=("rho", "mean"), rho_sd=("rho", "std"),
                                                                    n_sig=("p", lambda x: int((x < 0.05).sum())),
                                                                    n=("p", "size")).reset_index()
    g.to_csv(TAB / "t12_drift_summary.csv", index=False)
    for _, r in g.iterrows():
        k = KEY[r.dataset] + ("EGJ" if r.model == "EG-J" else "Base") + {"psi_score": "Psi", "alarm_rate": "Alarm"}[r.signal] + r.outcome.capitalize()
        mac(f"dr{k}Rho", r.rho, "{:+.2f}"); mac(f"dr{k}Sig", f"{r.n_sig}/{r.n}")
    dw = []
    if (EX / "drift_ieee.csv").exists():
        dw.append(pd.read_csv(EX / "drift_ieee.csv").assign(dataset="ieee"))
    if (EX / "drift_tx.csv").exists():
        dw.append(pd.read_csv(EX / "drift_tx.csv").assign(seed=0))
    dw = pd.concat(dw, ignore_index=True)
    for (ds, model), q in dw.groupby(["dataset", "model"]):
        k = KEY[ds] + ("EGJ" if model == "EG-J" else "Base")
        q0 = q[q.seed == q.seed.min()]
        mac(f"dw{k}FprMin", 100 * q0.fpr.min(), "{:.2f}"); mac(f"dw{k}FprMax", 100 * q0.fpr.max(), "{:.2f}")
        mac(f"dw{k}RecMin", q0.recall.min()); mac(f"dw{k}RecMax", q0.recall.max())
        mac(f"dw{k}PsiMax", q0.psi_score.max(), "{:.3f}"); mac(f"dw{k}PrevMin", 100 * q0.prevalence.min(), "{:.2f}")
        mac(f"dw{k}PrevMax", 100 * q0.prevalence.max(), "{:.2f}")

# IEEE data-source variability
if (EX / "ieee_batch_variability.csv").exists():
    bv = pd.read_csv(EX / "ieee_batch_variability.csv")
    bp = pd.read_csv(EX / "ieee_batch_profile.csv")
    bv.to_csv(TAB / "t13_ieee_batch_variability.csv", index=False)
    mac("bvTopCol", latex_escape(bv.iloc[0].column)); mac("bvTopJs", bv.iloc[0].mean_pairwise_js, "{:.3f}")
    mac("bvSecondCol", latex_escape(bv.iloc[1].column)); mac("bvSecondJs", bv.iloc[1].mean_pairwise_js, "{:.3f}")
    for c in ("isFraud", "identity_available", "TransactionAmt", "ProductCD", "DeviceType"):
        if c in set(bv.column):
            mac(f"bv{c.replace('_', '')}Js", bv.set_index("column").loc[c, "mean_pairwise_js"], "{:.3f}")
    mac("bvNBatches", len(bp)); mac("bvFraudMin", 100 * bp.fraud_rate.min(), "{:.2f}"); mac("bvFraudMax", 100 * bp.fraud_rate.max(), "{:.2f}")
    mac("bvIdMin", 100 * bp.identity_coverage.min(), "{:.1f}"); mac("bvIdMax", 100 * bp.identity_coverage.max(), "{:.1f}")
    bps = bp.sort_values("batch_30d")
    mac("bvIdFirst", 100 * bps.identity_coverage.iloc[0], "{:.1f}")
    mac("bvIdLaterMin", 100 * bps.identity_coverage.iloc[1:].min(), "{:.1f}"); mac("bvIdLaterMax", 100 * bps.identity_coverage.iloc[1:].max(), "{:.1f}")

# T14 deletion faithfulness
EXPL = [("modality_shapley", "Modality Shapley $|\\phi_m|$"), ("gate_contribution", "Gate contribution $|c_m|$"),
        ("raw_encoder_logit", "Raw encoder $|\\ell_m|$"), ("random", "Random ranking")]
frows = []
for name in ("uci", "sms", "ieee"):
    f = EX / f"faithfulness_{name}.json"
    if not f.exists():
        continue
    F = json.load(open(f, encoding="utf-8"))
    for k_, lab in EXPL:
        a = pd.DataFrame([x[k_] for x in F])
        frows.append({"dataset": name, "explainer": k_, "label": lab, "n_seeds": len(F),
                      **{c: a[c].mean() for c in a.columns}, **{c + "_sd": a[c].std() for c in a.columns}})
    mac(f"fa{KEY[name]}EffRandom", np.mean([x["effect_delete_random"] for x in F]), "{:.2f}")
    mac(f"fa{KEY[name]}Chance", np.mean([x["chance_top1"] for x in F]), "{:.2f}")
    mac(f"fa{KEY[name]}EffErr", max(x["shapley_efficiency_max_abs_error"] for x in F), "{:.1e}")
if frows:
    fa = pd.DataFrame(frows)
    fa.to_csv(TAB / "t14_faithfulness.csv", index=False)
    lines = [r"\begin{table*}[t]", r"\centering",
             r"\caption{Deletion faithfulness of modality-level explanations (test rows with $\ge 2$ available groups; mean $\pm$ s.d.\ over 5 seeds). Effect: mean $|z-z_{-m}|$ when the top- or bottom-ranked group is deleted (branch and joint-branch input). Flip: share of decisions at $\tau_{5\%}$ that change. Top-1: agreement of the explainer's top group with the group of largest true effect. $\rho$: Spearman rank agreement (rows with $\ge 3$ groups).}",
             r"\label{tab:faith}", r"\footnotesize", r"\begin{tabular}{llcccccc}", r"\toprule",
             r"Data & Explainer & Effect (top) & Effect (bottom) & Flip (top) & Flip (bottom) & Top-1 & $\rho$ \\", r"\midrule"]
    for name in ("uci", "sms", "ieee"):
        sub = fa[fa.dataset == name]
        first = True
        best_top1 = sub[sub.explainer != "random"].top1_agreement_with_true_effect.max()
        for _, r in sub.iterrows():
            t1s = f"{r.top1_agreement_with_true_effect:.3f}$\\pm${r.top1_agreement_with_true_effect_sd:.3f}"
            if np.isclose(r.top1_agreement_with_true_effect, best_top1):
                t1s = r"\textbf{" + t1s + "}"
            rho = f"{r.spearman_rank_agreement:.3f}" if pd.notna(r.spearman_rank_agreement) else "--"
            lines.append(f"{LAB[name] if first else ''} & {r.label} & {r.effect_delete_top:.3f} & {r.effect_delete_bottom:.3f} & "
                         f"{r.flip_rate_delete_top:.3f} & {r.flip_rate_delete_bottom:.3f} & {t1s} & {rho} \\\\")
            first = False
            k = KEY[name] + {"modality_shapley": "Shap", "gate_contribution": "Gate", "raw_encoder_logit": "Raw", "random": "Rnd"}[r.explainer]
            mac(f"fa{k}TopOne", r.top1_agreement_with_true_effect); mac(f"fa{k}Rho", r.spearman_rank_agreement)
            mac(f"fa{k}EffTop", r.effect_delete_top, "{:.2f}"); mac(f"fa{k}EffBot", r.effect_delete_bottom, "{:.2f}")
            mac(f"fa{k}FlipTop", r.flip_rate_delete_top); mac(f"fa{k}FlipBot", r.flip_rate_delete_bottom)
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{table*}"]
    (OUT / "t14_faith.tex").write_text("\n".join(lines), encoding="utf-8")

# T15 rule surrogate fidelity + IEEE rules
srows_ = []
for name in ("uci", "sms", "ieee"):
    f = EX / f"surrogate_{name}.json"
    if not f.exists():
        continue
    S = json.load(open(f, encoding="utf-8"))
    for v in ("modality_evidence", "with_joint"):
        if v in S[0]:
            a = pd.DataFrame([x[v] for x in S])
            srows_.append({"dataset": name, "variant": v, **{c: a[c].mean() for c in a.columns},
                           **{c + "_sd": a[c].std() for c in a.columns}})
if srows_:
    su = pd.DataFrame(srows_)
    su.to_csv(TAB / "t15_surrogate.csv", index=False)
    for _, r in su.iterrows():
        k = KEY[r.dataset] + ("Mod" if r.variant == "modality_evidence" else "Joint")
        mac(f"su{k}Acc", r.fidelity_accuracy); mac(f"su{k}Fone", r.fidelity_macro_f1); mac(f"su{k}Maj", r.majority_class_accuracy)
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Fidelity of the depth-3 rule surrogate of the three-tier policy on test rows (mean over 5 seeds). Inputs: availability flags and group logits, optionally with the joint-branch logit. Majority: accuracy of always predicting the most frequent tier.}",
             r"\label{tab:surrogate}", r"\footnotesize", r"\begin{tabular}{llccc}", r"\toprule",
             r"Data & Inputs & Accuracy & Macro-F1 & Majority \\", r"\midrule"]
    for _, r in su.iterrows():
        lines.append(f"{LAB[r.dataset]} & {'groups' if r.variant == 'modality_evidence' else 'groups + joint'} & "
                     f"{r.fidelity_accuracy:.3f} & {r.fidelity_macro_f1:.3f} & {r.majority_class_accuracy:.3f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT / "t15_surrogate.tex").write_text(fit_col("\n".join(lines)), encoding="utf-8")
rf_ = EX / "rules_ieee_seed0.json"
if rf_.exists():
    R = json.load(open(rf_, encoding="utf-8"))["modality_evidence"]
    tiers = {0: "normal", 1: "warning", 2: "review"}
    lines = [r"\begin{table*}[t]", r"\centering",
             r"\caption{IEEE-CIS, seed 0: rules of the modality-level surrogate (sorted by test support). Logits are encoder log-odds; \texttt{avail\_identity\_device} is 1 when identity evidence exists.}",
             r"\label{tab:rules}", r"\footnotesize", r"\begin{tabular}{p{11.5cm}lcc}", r"\toprule",
             r"IF & THEN tier & Support & Confidence \\", r"\midrule"]
    for r in R:
        cond = latex_escape(r["rule"]).replace(" AND ", r" $\wedge$ ").replace("<=", r"$\le$").replace(">", r"$>$")
        lines.append(f"{cond} & {tiers[r['predicts_tier']]} & {r['test_support']:.3f} & {r['test_confidence']:.3f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (OUT / "t16_rules.tex").write_text("\n".join(lines), encoding="utf-8")
    top = R[0]
    mac("ruleTopSupport", top["test_support"]); mac("ruleTopConf", top["test_confidence"])

# T17 novelty strata
nrows_ = []
for name in ("uci", "sms", "ieee"):
    f = EX / f"novelty_strata_{name}.csv"
    if f.exists():
        d = pd.read_csv(f)
        base = d[d.method != "EG-J"]
        egj = d[d.method == "EG-J"]
        g1 = egj.groupby("stratum").agg(n=("n", "mean"), n_pos=("n_pos", "mean"), egj=("auprc", "mean"), egj_sd=("auprc", "std"),
                                         egj_roc=("auroc", "mean")).reset_index()
        g2 = base.groupby(["seed", "stratum"]).auprc.mean().groupby("stratum").agg(["mean", "std"]).reset_index()
        g3 = base.groupby(["seed", "stratum"]).auroc.mean().groupby("stratum").mean().rename("base_roc").reset_index()
        g = g1.merge(g2, on="stratum").merge(g3, on="stratum")
        g["dataset"] = name
        nrows_.append(g)
if nrows_:
    nv = pd.concat(nrows_, ignore_index=True)
    nv.to_csv(TAB / "t17_novelty_strata.csv", index=False)
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Novelty-stratified test AUPRC (mean $\pm$ s.d.\ over 5 seeds). Near-duplicate: a training/validation row within Hamming distance 1 (UCI) or cosine $\ge 0.9$ (SMS). Seen entity: card key observed before the test period (IEEE-CIS). Baseline: the validation-selected strongest baseline of each seed.}",
             r"\label{tab:novelty}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{llrrcc}", r"\toprule",
             r"Data & Stratum & $n$ & Pos. & EG-J & Baseline \\", r"\midrule"]
    for _, r in nv.iterrows():
        lines.append(f"{LAB[r.dataset]} & {latex_escape(r.stratum)} & {r.n:,.0f} & {r.n_pos:,.0f} & {r.egj:.4f}$\\pm${r.egj_sd:.4f} & {r['mean']:.4f}$\\pm${r['std']:.4f} \\\\")
        k = KEY[r.dataset] + ("Seen" if any(t in r.stratum for t in ("near", "seen")) else "New")
        mac(f"nv{k}N", f"{r.n:,.0f}"); mac(f"nv{k}Egj", r.egj, "{:.4f}"); mac(f"nv{k}Base", r["mean"], "{:.4f}")
        mac(f"nv{k}EgjRoc", r.egj_roc, "{:.4f}"); mac(f"nv{k}Pos", f"{r.n_pos:,.0f}")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT / "t17_novelty.tex").write_text(fit_col("\n".join(lines)), encoding="utf-8")
    for name in ("uci", "sms", "ieee"):
        sub = nv[nv.dataset == name]
        if len(sub):
            seen = sub[sub.stratum.str.contains("near|seen")]
            if len(seen):
                mac(f"nv{KEY[name]}SeenFrac", 100 * seen.n.iloc[0] / sub.n.sum(), "{:.1f}")

# T18 single-feature sanity baselines
sf = []
for name in ("uci", "sms", "ieee"):
    f = EX / f"single_feature_{name}.csv"
    if f.exists():
        d = pd.read_csv(f); d["dataset"] = name; sf.append(d)
if (EX / "single_feature_tx.csv").exists():
    sf.append(pd.read_csv(EX / "single_feature_tx.csv"))
if sf:
    sf = pd.concat(sf, ignore_index=True)
    sf.to_csv(TAB / "t18_single_feature.csv", index=False)
    best_model = {"uci": ("uci", "EG-J"), "sms": ("sms", "EG-J"), "ieee": ("ieee", "EG-J"),
                  "ulb": ("ulb", "concat:rf"), "paysim": ("paysim", "concat:rf")}
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Single-feature sanity baselines: the raw column (and orientation) with the best validation AUPRC, applied unchanged to the test data. UCI: mean over 5 seeds (most frequent feature shown); others: fixed split. Best model: mean test AUPRC of EG-J (UCI, SMS, IEEE-CIS) or of the random forest (ULB, PaySim).}",
             r"\label{tab:sanity}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{llccc}", r"\toprule",
             r"Data & Feature & AUROC & AUPRC & Best model AUPRC \\", r"\midrule"]
    for name in ("uci", "sms", "ieee", "ulb", "paysim"):
        d = sf[sf.dataset == name]
        if not len(d):
            continue
        rows_m = load(name)
        bm = float("nan")
        if rows_m is not None:
            rr = rows_m[(rows_m.method == best_model[name][1])]
            if "scenario" in rr:
                rr = rr[rr.scenario == "natural"]
            rr = rr[rr.dataset.isin(["uci_phishing", "sms_spam", "ieee_cis", "ulb_ccfraud", "paysim"])]
            bm = rr.auprc.mean()
        feat = d.feature.mode().iloc[0]
        lines.append(f"{LAB[name]} & \\texttt{{{latex_escape(feat)}}} & {d.test_auroc.mean():.3f} & {d.test_auprc.mean():.3f} & {bm:.3f} \\\\")
        mac(f"sf{KEY[name]}Feat", r"\texttt{" + latex_escape(feat) + "}"); mac(f"sf{KEY[name]}Auprc", d.test_auprc.mean())
        mac(f"sf{KEY[name]}Auroc", d.test_auroc.mean())
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT / "t18_sanity.tex").write_text(fit_col("\n".join(lines)), encoding="utf-8")

# Appendix A1: per-seed AUPRC
per = []
for name in ("uci", "sms", "ieee", "ulb", "paysim"):
    d = load(name)
    if d is None:
        continue
    if "scenario" in d:
        d = d[d.scenario == "natural"]
    per.append(d[["dataset", "seed", "method", "auprc", "auroc"]])
per = rename(pd.concat(per, ignore_index=True))
per.to_csv(TAB / "a1_per_seed.csv", index=False)
SHOW_A = ["concat:rf", "concat:hgb", "concat:hgb-moddrop", "concat:tfidf_word+char_lr", "stacking", "EG", "EG-J"]
pv = per[per.method.isin(SHOW_A)].pivot_table(index=["dataset", "method"], columns="seed", values="auprc")
lines = [r"\begin{table*}[t]", r"\centering", r"\caption{Per-seed test AUPRC (natural evidence availability).}",
         r"\label{tab:perseed}", r"\footnotesize", r"\begin{tabular}{ll" + "c" * pv.shape[1] + "cc}", r"\toprule",
         r"Data & Model & " + " & ".join(f"Seed {c}" for c in pv.columns) + r" & Mean & s.d. \\", r"\midrule"]
prev = None
for (ds, meth), row in pv.iterrows():
    if prev is not None and ds != prev:
        lines.append(r"\midrule")
    lines.append(f"{ds if ds != prev else ''} & {latex_escape(meth)} & " + " & ".join(f"{v:.4f}" for v in row.values)
                 + f" & {np.nanmean(row.values):.4f} & {np.nanstd(row.values, ddof=1):.4f} \\\\")
    prev = ds
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
(OUT / "a1_perseed.tex").write_text("\n".join(lines), encoding="utf-8")

# ---------------------------------------------------------------- environment + macros file
env = json.load(open(ROOT / "manifests" / "environment.json", encoding="utf-8"))["environment"]
mac("envPython", env["python"]); mac("envSklearn", env["sklearn"]); mac("envNumpy", env["numpy"]); mac("envPandas", env["pandas"])
with open(OUT / "results_macros.tex", "w", encoding="utf-8") as fh:
    fh.write("% AUTO-GENERATED by paper/make_paper_assets.py from results/*. Do not edit.\n")
    for k, v in sorted(macros.items()):
        safe = "".join(ch for ch in k if ch.isalpha())
        fh.write(f"\\newcommand{{\\R{safe}}}{{{v}}}\n")
print(f"{len(macros)} macros, tables in {OUT}")
