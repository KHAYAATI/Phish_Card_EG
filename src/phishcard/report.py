"""Tables (CSV + LaTeX) and publication figures generated from result files."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150, "savefig.bbox": "tight"})


def latex_escape(s: str) -> str:
    return (str(s).replace("\\", r"\textbackslash{}").replace("_", r"\_").replace("%", r"\%")
            .replace("&", r"\&").replace("#", r"\#"))


def summarize(rows: pd.DataFrame, metrics, by=("dataset", "method")) -> pd.DataFrame:
    g = rows.groupby(list(by))[list(metrics)]
    mean, sd, n = g.mean(), g.std(ddof=1), g.size()
    out = mean.copy()
    for m in metrics:
        out[m + "_sd"] = sd[m]
    out["n_seeds"] = n
    return out.reset_index()


METRIC_LABELS = {"auroc": "AUROC", "auprc": "AUPRC", "f1": "F1", "mcc": "MCC", "brier": "Brier",
                 "ece": "ECE", "recall_at_valfpr_0p01": r"Rec@1\%FPR", "recall_at_valfpr_0p001": r"Rec@0.1\%FPR",
                 "precision": "Precision", "recall": "Recall"}


def to_latex_table(df: pd.DataFrame, metrics, path, caption, label, digits=3, bold_max=True,
                   group_col="dataset"):
    lines = [r"\begin{table*}[t]", r"\centering", r"\caption{" + caption + "}", r"\label{" + label + "}",
             r"\footnotesize", r"\begin{tabular}{ll" + "c" * len(metrics) + "}", r"\toprule",
             "Dataset & Method & " + " & ".join(METRIC_LABELS.get(m, latex_escape(m)) for m in metrics) + r" \\", r"\midrule"]
    for ds, sub in df.groupby(group_col, sort=False):
        best = {m: sub[m].max() if m not in ("brier", "ece", "fpr") else sub[m].min() for m in metrics}
        first = True
        for _, r in sub.iterrows():
            cells = []
            for m in metrics:
                v = r[m]
                sd = r.get(m + "_sd", np.nan)
                s = f"{v:.{digits}f}" + (f"$\\pm${sd:.{digits}f}" if pd.notna(sd) and r.get("n_seeds", 1) > 1 else "")
                if bold_max and np.isclose(v, best[m]):
                    s = r"\textbf{" + s + "}"
                cells.append(s)
            lines.append((latex_escape(ds) if first else "") + " & " + latex_escape(r["method"]) + " & "
                         + " & ".join(cells) + r" \\")
            first = False
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{table*}"]
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def fig_pr_curves(y, preds: dict, path, title):
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for name, p in preds.items():
        pr, rc, _ = precision_recall_curve(y, p)
        ax.plot(rc, pr, lw=1.1, label=name)
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title(title)
    ax.legend(fontsize=6, frameon=False, loc="lower left")
    fig.savefig(path); fig.savefig(str(path).replace(".pdf", ".png"), dpi=300); plt.close(fig)


def fig_reliability(y, preds: dict, path, title, n_bins=10):
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    ax.plot([0, 1], [0, 1], "k:", lw=0.8)
    bins = np.linspace(0, 1, n_bins + 1)
    for name, p in preds.items():
        idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
        xs, ys = [], []
        for b in range(n_bins):
            m = idx == b
            if m.sum() >= 20:
                xs.append(p[m].mean()); ys.append(y[m].mean())
        ax.plot(xs, ys, marker="o", ms=2.5, lw=1, label=name)
    ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Observed frequency"); ax.set_title(title)
    ax.legend(fontsize=6, frameon=False)
    fig.savefig(path); fig.savefig(str(path).replace(".pdf", ".png"), dpi=300); plt.close(fig)


def fig_scenarios(df: pd.DataFrame, path, title, metric="auprc"):
    piv = df.pivot_table(index="scenario", columns="method", values=metric, aggfunc="mean")
    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    piv.plot(kind="bar", ax=ax, width=0.85)
    ax.set_ylabel(metric.upper()); ax.set_xlabel(""); ax.set_title(title)
    lo = max(0.0, np.nanmin(piv.values) - 0.05)
    ax.set_ylim(lo, 1.0 if np.nanmax(piv.values) > 0.9 else np.nanmax(piv.values) + 0.05)
    ax.legend(fontsize=6, frameon=False, ncol=4, loc="lower left")
    plt.xticks(rotation=30, ha="right")
    fig.savefig(path); fig.savefig(str(path).replace(".pdf", ".png"), dpi=300); plt.close(fig)


def fig_gates(G: np.ndarray, A: np.ndarray, names, path, title):
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    data = [G[A[:, k] > 0, k] for k in range(len(names))]
    ax.boxplot(data, showfliers=False)
    ax.set_xticks(range(1, len(names) + 1), names, rotation=20, ha="right")
    ax.set_ylabel("Gate weight $g_m$"); ax.set_title(title)
    fig.savefig(path); fig.savefig(str(path).replace(".pdf", ".png"), dpi=300); plt.close(fig)


def fig_bar(df, x, y, hue, path, title, ylabel):
    piv = df.pivot_table(index=x, columns=hue, values=y, aggfunc="mean")
    err = df.pivot_table(index=x, columns=hue, values=y, aggfunc="std")
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    piv.plot(kind="bar", yerr=err, ax=ax, capsize=2, width=0.8)
    ax.set_title(title); ax.set_ylabel(ylabel); ax.set_xlabel("")
    ax.legend(fontsize=6, frameon=False); plt.xticks(rotation=0)
    fig.savefig(path); fig.savefig(str(path).replace(".pdf", ".png"), dpi=300); plt.close(fig)


# ----------------------------------------------------------------------------
# Extended figure set: ROC, confusion matrices, histograms, pies, heatmaps ...
# ----------------------------------------------------------------------------
from sklearn.metrics import confusion_matrix, roc_curve  # noqa: E402


def _save(fig, path):
    fig.savefig(path); fig.savefig(str(path).replace(".pdf", ".png"), dpi=300); plt.close(fig)


def fig_roc(y, preds: dict, path, title):
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for name, p in preds.items():
        f, t, _ = roc_curve(y, p)
        ax.plot(f, t, lw=1.1, label=name)
    ax.plot([0, 1], [0, 1], "k:", lw=0.7)
    ax.set_xscale("symlog", linthresh=1e-3); ax.set_xlim(0, 1)
    ax.set_xlabel("False-positive rate (symlog)"); ax.set_ylabel("True-positive rate"); ax.set_title(title)
    ax.legend(fontsize=6, frameon=False, loc="lower right")
    _save(fig, path)


def fig_confusion_grid(y, preds: dict, thresholds: dict, path, title):
    k = len(preds)
    fig, axes = plt.subplots(1, k, figsize=(1.9 * k, 2.0))
    axes = np.atleast_1d(axes)
    for ax, (name, p) in zip(axes, preds.items()):
        cm = confusion_matrix(y, (p >= thresholds[name]).astype(int), labels=[0, 1])
        cmn = cm / cm.sum(1, keepdims=True)
        ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]}\n({cmn[i, j]:.1%})", ha="center", va="center", fontsize=6,
                        color="white" if cmn[i, j] > 0.6 else "black")
        ax.set_xticks([0, 1], ["pred 0", "pred 1"]); ax.set_yticks([0, 1], ["true 0", "true 1"])
        ax.set_title(name, fontsize=7)
    fig.suptitle(title, fontsize=8)
    _save(fig, path)


def fig_score_hist(y, p, path, title, bins=40):
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    ax.hist(p[y == 0], bins=bins, range=(0, 1), alpha=0.6, density=True, label="negative", color="#4c72b0")
    ax.hist(p[y == 1], bins=bins, range=(0, 1), alpha=0.6, density=True, label="positive", color="#dd8452")
    ax.set_yscale("log"); ax.set_xlabel("Predicted probability"); ax.set_ylabel("Density (log)")
    ax.set_title(title); ax.legend(fontsize=6, frameon=False)
    _save(fig, path)


def fig_pie(counts: dict, path, title):
    fig, ax = plt.subplots(figsize=(3.0, 2.6))
    labels = list(counts); vals = [counts[k] for k in labels]
    ax.pie(vals, labels=[f"{l}\n{v:,}" for l, v in zip(labels, vals)], autopct="%1.2f%%",
           startangle=90, textprops={"fontsize": 6}, wedgeprops={"linewidth": 0.5, "edgecolor": "white"})
    ax.set_title(title)
    _save(fig, path)


def fig_heatmap(M: pd.DataFrame, path, title, cmap="RdBu_r", vmin=-1, vmax=1, figsize=(6.5, 5.5), annot=False):
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(M.values, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(M.shape[1]), M.columns, rotation=90, fontsize=5)
    ax.set_yticks(range(M.shape[0]), M.index, fontsize=5)
    if annot:
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M.values[i, j]:.2f}", ha="center", va="center", fontsize=4)
    fig.colorbar(im, ax=ax, fraction=0.03)
    ax.set_title(title)
    _save(fig, path)


def fig_barh(series: pd.Series, path, title, xlabel, err=None):
    s = series.sort_values()
    fig, ax = plt.subplots(figsize=(3.4, 0.18 * len(s) + 0.8))
    ax.barh(range(len(s)), s.values, xerr=None if err is None else err.reindex(s.index).values,
            color="#4c72b0", capsize=1.5)
    ax.set_yticks(range(len(s)), s.index, fontsize=6)
    ax.set_xlabel(xlabel); ax.set_title(title)
    _save(fig, path)


def fig_seed_box(rows: pd.DataFrame, metric, path, title):
    meths = [m for m in rows.method.unique() if not m.startswith("single:")]
    data = [rows[rows.method == m][metric].values for m in meths]
    fig, ax = plt.subplots(figsize=(3.6, 2.4))
    ax.boxplot(data, showmeans=True)
    ax.set_xticks(range(1, len(meths) + 1), meths, rotation=35, ha="right", fontsize=6)
    ax.set_ylabel(metric.upper()); ax.set_title(title)
    _save(fig, path)


def fig_cost(rows: pd.DataFrame, path, title):
    r = rows.groupby("method")[["latency_ms_per_1k", "size_mb"]].mean().dropna()
    r = r[~r.index.str.startswith("single:")]
    r = r[(r["latency_ms_per_1k"] > 0) & (r["size_mb"] > 0)]
    if len(r) == 0:
        return
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.3))
    r["latency_ms_per_1k"].sort_values().plot.barh(ax=axes[0], color="#55a868")
    axes[0].set_xlabel("ms per 1,000 rows (log)"); axes[0].set_xscale("log")
    r["size_mb"].sort_values().plot.barh(ax=axes[1], color="#c44e52")
    axes[1].set_xlabel("Serialized size (MB, log)"); axes[1].set_xscale("log")
    for a in axes:
        a.tick_params(axis="y", labelsize=6); a.set_ylabel("")
    fig.suptitle(title, fontsize=8)
    _save(fig, path)


def fig_hist_feature(values: dict, path, title, xlabel, bins=50, logx=False):
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for name, v in values.items():
        v = v[np.isfinite(v)]
        if logx:
            v = np.log10(v + 1)
        ax.hist(v, bins=bins, alpha=0.55, density=True, label=name)
    ax.set_xlabel(xlabel); ax.set_ylabel("Density"); ax.set_title(title)
    ax.legend(fontsize=6, frameon=False)
    _save(fig, path)
