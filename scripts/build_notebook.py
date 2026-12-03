"""Build notebooks/PhishCard_Full_Experiment.ipynb from the source modules so that the
notebook contains THE FULL CODE (every module inlined, no dependency on src/) and is
always identical to the package that produced the results.

Usage:
    python scripts/build_notebook.py                 # build the notebook
    python scripts/build_notebook.py --execute quick # build + execute a copy in quick mode
"""
import argparse
import contextlib
import io
import json
import re
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "phishcard"
ORDER = ["utils", "data", "splits", "leakage", "metrics", "models", "fusion", "stats",
         "explain", "report", "manifest", "experiments", "pipeline", "analysis", "pipeline_extra"]

TITLES = {
    "utils": "Utilities: seeds, streaming SHA-256, JSON, environment capture",
    "data": "Dataset loaders and evidence groups (modalities)",
    "splits": "Leakage-aware partitioning (chronological / duplicate-aware)",
    "leakage": "Automated leakage and integrity checks",
    "metrics": "Metrics (thresholds always chosen on validation data)",
    "models": "Baselines and modality encoders (CPU, scikit-learn)",
    "fusion": "Evidence-gated fusion (C1) and fusion baselines",
    "stats": "Bootstrap confidence intervals and paired comparisons",
    "explain": "Auditable explanations and decision policy (C4)",
    "report": "Figures (curves, matrices, histograms, pies, heatmaps) and tables",
    "manifest": "Provenance and integrity manifest",
    "experiments": "Experiment drivers",
    "pipeline": "Pipeline steps (each writes its own outputs)",
    "analysis": "Revision analyses: Wilson CIs, Holm, conformal re-thresholding, drift, variability, Shapley, faithfulness, rules",
    "pipeline_extra": "Revision steps: explanation quality, audit strata, operational reliability, figures",
}


def strip_relative_imports(src: str) -> str:
    src = re.sub(r"^[ \t]*from \.[\w\.]* import \([^)]*\)[ \t]*\n", "", src, flags=re.M | re.S)
    src = re.sub(r"^[ \t]*from \.[\w\.]* import [^\n]*\n", "", src, flags=re.M)
    src = re.sub(r"^[ \t]*from \. import [^\n]*\n", "", src, flags=re.M)
    src = re.sub(r"\bD\.(?=[A-Za-z_])", "", src)       # data module alias
    src = re.sub(r"\bR\.(?=[A-Za-z_])", "", src)       # report module alias
    src = re.sub(r"\bAN\.(?=[A-Za-z_])", "", src)      # analysis module alias
    return src


CONFIG_CELL = r"""
# ---------------------------------------------------------------------------------------------
# 1) WHERE ARE THE DATA?  Folder with the original files (or the Kaggle zips, see cell 0b).
#    Windows example:  r"C:\Users\KHAYATI MED\Downloads\Phishing_Bank_card\Data_sets"
DATA_DIR = r"__DATA_DIR__"
# 2) WHAT TO RUN?
MODE    = "__MODE__"   # "full" = all rows (article) | "quick" = smoke test (a few minutes)
PROFILE = "paper"      # "paper" = reproduces the article | "extended" = 10 seeds, bootstrap 2000,
                       #  500 RF trees, written to results_extended/ (the article results are kept)
# 3) HOW MANY CPU THREADS?  "auto" = all logical CPUs minus 2 (i5-14500: 20 -> 18 workers)
N_THREADS = "auto"
# ---------------------------------------------------------------------------------------------
import os, sys, warnings
from pathlib import Path
_n = max(1, (os.cpu_count() or 2) - 2) if N_THREADS == "auto" else int(N_THREADS)
# must be set BEFORE NumPy / scikit-learn are imported (OpenMP + BLAS thread pools)
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = str(_n)
os.environ["PHISHCARD_N_JOBS"] = str(_n)     # random forests / joblib
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
warnings.filterwarnings("ignore", category=UserWarning)

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
PROJECT_ROOT.mkdir(parents=True, exist_ok=True)
cfg_path = PROJECT_ROOT / "config.yaml"
if not cfg_path.exists():   # standalone use: write the configuration shipped with the article
    cfg_path.write_text(EMBEDDED_CONFIG, encoding="utf-8")
    print("config.yaml written to", cfg_path)
print("Project root:", PROJECT_ROOT)
# a relative DATA_DIR is read from the project folder (same rule as config.yaml):
# "../Data_sets" = a Data_sets folder placed NEXT TO PhishCard_Project
DATA_PATH = Path(DATA_DIR) if Path(DATA_DIR).is_absolute() else (PROJECT_ROOT / DATA_DIR).resolve()
print("Data dir    :", DATA_PATH, "(found)" if DATA_PATH.is_dir() else "(NOT FOUND - check DATA_DIR)")
print("Threads     :", _n, "of", os.cpu_count(), "logical CPUs")
"""

MACHINE_CELL = r"""
import platform, zipfile, shutil
print(platform.platform(), "|", platform.processor() or platform.machine(), "| Python", platform.python_version())
try:
    import psutil
    vm = psutil.virtual_memory()
    print(f"RAM: {vm.total / 2**30:.1f} GB total, {vm.available / 2**30:.1f} GB available")
    if vm.available / 2**30 < 6:
        print("WARNING: less than 6 GB free. IEEE-CIS needs about 4.5 GB at its peak. Close other "
              "applications (browser, VS Code instances) before running the full mode.")
    sw = psutil.swap_memory()
    print(f"Page file: {sw.used / 2**30:.1f} GB used of {sw.total / 2**30:.1f} GB")
except ImportError:
    print("psutil not installed (pip install psutil) - RAM check skipped")

# Extract the Kaggle archives in place if the CSV files are missing (only the expected members).
data_dir = DATA_PATH
wanted = {"train_transaction.csv", "train_identity.csv", "test_transaction.csv", "test_identity.csv",
          "sample_submission.csv", "PS_20174392719_1491204439457_log.csv", "creditcard.csv"}
for z in sorted(data_dir.glob("*.zip")):
    with zipfile.ZipFile(z) as zf:
        for info in zf.infolist():
            name = Path(info.filename).name
            if name in wanted and not (data_dir / name).exists():
                print("extracting", name, "from", z.name)
                with zf.open(info) as src, open(data_dir / name, "wb") as dst:
                    shutil.copyfileobj(src, dst, length=16 * 2**20)
# the UCI file is sometimes saved with an underscore or without the .arff extension
for a, b in (("Training_Dataset.arff", "Training Dataset.arff"), (".old", ".old.arff")):
    if (data_dir / a).exists() and not (data_dir / b).exists():
        shutil.copyfile(data_dir / a, data_dir / b)
print("files in DATA_DIR:", sorted(p.name for p in data_dir.iterdir() if p.is_file()))
"""


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(True)}


def build(mode="full", data_dir="../Data_sets"):
    cells = [md(f"""
# PhishCard-EG — complete, reproducible experiment notebook

**PhishCard-EG: an auditable evidence-gated pipeline for phishing and payment-card fraud
detection under missing evidence and temporal shift** (Results in Engineering version)

This notebook contains the **entire code base** (all modules are inlined below, identical to
`src/phishcard/`). It runs on Windows/Linux/macOS, CPU only, from top to bottom.

* **Task A** — phishing detection: UCI Phishing Websites (4 evidence groups), SMS Spam Collection (3 views).
* **Task B** — transaction fraud: ULB credit-card, IEEE-CIS (3 modalities, identity naturally missing), PaySim (simulated).
* **Task C** — phishing-to-payment linkage: **not evaluated**. The public phishing and
  transaction datasets are unpaired; no row of one dataset is ever fused with a row of another.

Rules enforced by the code: preprocessing fitted on training rows only; thresholds and calibration
fitted on validation rows only; the test partition is used once; duplicates never cross partitions;
chronological splits for timestamped data. Nothing is downloaded and no live content is executed.

**Run it on your PC (tested configuration: Windows 11, Intel i5-14500 with 20 logical CPUs, 16 GB RAM).**
1. Install Python 3.13, then in a terminal: `py -3.13 -m venv .venv`, `.venv\\Scripts\\activate`,
   `pip install -r requirements-lock.txt` (or: `pip install numpy pandas scipy scikit-learn matplotlib pyyaml psutil jupyter`).
2. Put the data files (or the Kaggle `.zip` archives) in one folder and set `DATA_DIR` in cell 0.
3. Close memory-hungry applications: IEEE-CIS needs about 4.5 GB of free RAM at its peak.
4. *Run All*. Cell 0 uses all logical CPUs minus two (18 threads on an i5-14500) for the
   gradient-boosting and random-forest models.

**Modes.** `MODE = "quick"` is a smoke test (transactions subsampled, 1 seed, smaller models, a few minutes).
`MODE = "full"` reproduces the article (all rows, 5 seeds). It took about 2.5 h on 2 cores in the build
environment; with 18 threads expect roughly 40 min to 1.5 h, depending on disk and RAM.
`PROFILE = "extended"` adds statistical power (10 seeds, 2,000 bootstrap resamples, 500 trees) and writes
to `results_extended/` so the article results are never overwritten; it takes about twice as long.
The notebook is self-contained: if `config.yaml` is missing it is written from the embedded copy.
"""),
             md("## 0. Configuration for your PC — edit `DATA_DIR` (and optionally `PROFILE`)"),
             code(CONFIG_CELL.replace("__DATA_DIR__", data_dir).replace("__MODE__", mode)),
             md("## 0b. Machine check (CPU threads, RAM) and data preparation (extracts the Kaggle zips if needed)"),
             code(MACHINE_CELL),
             md("## 1. Source code (inlined modules)\nEach cell below is one module of the package.")]
    cells.insert(1, code("EMBEDDED_CONFIG = " + repr((ROOT / "config.yaml").read_text(encoding="utf-8"))))
    cells.insert(1, md("### Embedded configuration (written to `config.yaml` only if that file does not exist)"))
    for name in ORDER:
        src = (SRC / f"{name}.py").read_text(encoding="utf-8")
        cells.append(md(f"### 1.{ORDER.index(name) + 1} `{name}.py` — {TITLES[name]}"))
        cells.append(code(strip_relative_imports(src)))
    tests = (ROOT / "tests" / "test_core.py").read_text(encoding="utf-8")
    tests = re.sub(r"^sys\.path\.insert.*\n", "", tests, flags=re.M)
    tests = re.sub(r"^from phishcard[^\n]*\n", "", tests, flags=re.M)
    cells += [md("## 2. Unit tests (integrity, leakage prevention, fusion gradient)"),
              code(tests + '''

import tempfile, inspect
_n = 0
for _name, _fn in list(globals().items()):
    if _name.startswith("test_") and callable(_fn):
        if "tmp_path" in inspect.signature(_fn).parameters:
            with tempfile.TemporaryDirectory() as d:
                _fn(Path(d))
        else:
            _fn()
        _n += 1
print(f"{_n} unit tests passed")
''')]
    steps = [
        ("3. Context, file check and environment", '''
ctx = Ctx(PROJECT_ROOT, "config.yaml", mode=MODE, profile=PROFILE,
          data_dir=str(DATA_PATH))
print("mode:", ctx.cfg["mode"], "| profile:", ctx.profile, "| seeds:", ctx.seeds,
      "| results ->", ctx.res.name, "| RF/joblib workers:", os.environ["PHISHCARD_N_JOBS"])
files = check_files(ctx)
files
'''),
        ("4. Provenance manifest (streaming SHA-256 of every original file)", '''
man = step_manifest(ctx)
man[["dataset", "local_filename", "size_bytes", "rows", "columns", "sha256", "download_date", "documentation_date"]]
'''),
        ("5. Data audits (duplicates, conflicting labels, `.old.arff`, missingness, temporal ranges)", '''
import json
a_uci = step_audit_uci(ctx); a_sms = step_audit_sms(ctx); a_tx = step_audit_tx(ctx)
print(json.dumps({"uci": {k: a_uci[k] for k in ("shape", "prevalence", "duplicates")},
                  "old_arff": {k: a_uci["old_arff"].get(k) for k in ("shape", "n_features_with_different_value_sets", "conclusion")},
                  "sms": a_sms, "ulb": a_tx["ulb"],
                  "ieee": {k: a_tx["ieee"][k] for k in ("shape_after_join", "prevalence", "identity_coverage")},
                  "paysim": {k: a_tx["paysim"][k] for k in ("rows", "prevalence", "steps", "isFlaggedFraud_sum")}}, indent=1))
'''),
        ("6. Task A — UCI Phishing Websites (evidence-gated fusion, ablations, missing evidence)", '''
step_uci(ctx)
import pandas as pd
pd.set_option("display.width", 200)
r = pd.read_csv(ctx.res / "rows_uci.csv")
summarize(r, ["auroc", "auprc", "f1", "mcc", "ece", "recall_at_valfpr_0p01"]).round(4)
'''),
        ("6b. Duplicate leakage: random row split vs duplicate-aware split", '''
d = step_uci_dup_leakage(ctx)
d.groupby(["protocol", "method"])[["auroc", "auprc", "f1", "test_rows_with_exact_duplicate_in_train"]].mean().round(4)
'''),
        ("7. Task A — SMS Spam Collection (3 views; spam is NOT bank phishing)", '''
step_sms(ctx)
r = pd.read_csv(ctx.res / "rows_sms.csv")
summarize(r, ["auroc", "auprc", "f1", "mcc", "ece", "recall_at_valfpr_0p01"]).round(4)
'''),
        ("8. Task B — ULB credit-card fraud (chronological split)", '''
step_ulb(ctx)
summarize(pd.read_csv(ctx.res / "rows_ulb.csv"), ["auroc", "auprc", "f1", "mcc", "ece", "recall_at_valfpr_0p01"]).round(4)
'''),
        ("9. Task B — PaySim (simulated; pre-authorisation features vs post-event leakage)", '''
step_paysim(ctx)
summarize(pd.read_csv(ctx.res / "rows_paysim.csv"), ["auroc", "auprc", "f1", "mcc", "ece", "recall_at_valfpr_0p01"]).round(4)
'''),
        ("10. Task B — IEEE-CIS (chronological; identity evidence naturally missing)", '''
step_ieee(ctx)
summarize(pd.read_csv(ctx.res / "rows_ieee.csv"), ["auroc", "auprc", "f1", "mcc", "ece", "recall_at_valfpr_0p01"]).round(4)
'''),
        ("11. All figures (ROC, PR, confusion matrices, histograms, pies, heatmaps, scenarios, costs)", '''
made = step_all_figures(ctx)
print(len(made), "figure groups written to", ctx.fig)
try:
    from IPython.display import Image, display
    for name in ["pr_uci", "roc_ieee", "cm_uci", "scenarios_uci", "scenarios_ieee", "pie_paysim_fraud_types",
                 "corr_uci", "ieee_missingness", "paysim_time"]:
        p = ctx.fig / f"{name}.png"
        if p.exists():
            display(Image(filename=str(p), width=520))
except ImportError:
    print("IPython not available: open the PNG/PDF files in figures/")
'''),
        ("11b. Revision analyses — explanation faithfulness, rule surrogate, novelty strata, sanity baselines", '''
# Re-fits the fusion experiment per seed (same seeds/splits, no scenarios) and analyses the fitted models.
step_xai_audit(ctx)
pd.read_csv(ctx.res / "extra" / "novelty_strata_uci.csv").groupby(["method", "stratum"])[["n", "auprc"]].mean().round(4)
'''),
        ("11c. Revision analyses — operating points (Wilson CIs), Holm, re-thresholding, drift monitoring", '''
step_operational(ctx)
step_revision_figures(ctx)
pd.read_csv(ctx.res / "extra" / "operating_points.csv").round(4).head(20)
'''),
        ("11d. Figure gallery (every figure produced by this run, shown inline)", '''
import base64, html as _html
class FigureGallery:
    """Displays every PNG in figures/ inline (curves, histograms, confusion matrices, pies, heatmaps...)."""
    def __init__(self, folder):
        self.paths = sorted(Path(folder).glob("*.png"))
    def __repr__(self):
        return f"FigureGallery({len(self.paths)} figures)"
    def _repr_html_(self):
        parts = []
        for p in self.paths:
            b64 = base64.b64encode(p.read_bytes()).decode()
            parts.append(f'<figure style="display:inline-block;width:48%;margin:4px;vertical-align:top">'
                         f'<img style="width:100%" src="data:image/png;base64,{b64}"/>'
                         f'<figcaption><code>{_html.escape(p.name)}</code></figcaption></figure>')
        return "".join(parts)
print(len(list((PROJECT_ROOT / "figures").glob("*.png"))), "figures")
FigureGallery(PROJECT_ROOT / "figures")
'''),
        ("12. Derived-file manifest (SHA-256 of every split index, result and figure)", '''
n = step_derived_manifest(ctx)
print(n, "derived files hashed ->", ctx.man / "derived_manifest.csv")
'''),
        ("13. Paper tables and numbers (generated from the result files only)", '''
import runpy
assets = PROJECT_ROOT / "paper" / "make_paper_assets.py"
if PROFILE != "paper":
    print("Paper tables are built from the 'paper' profile only; extended results are in", ctx.res)
elif assets.exists():
    runpy.run_path(str(assets), run_name="__main__")
    print((PROJECT_ROOT / "paper" / "generated" / "results_macros.tex").read_text(encoding="utf-8")[:1500])
else:
    print("paper/ folder not found (standalone notebook): tables are in", ctx.res / "tables")
'''),
    ]
    for title, src in steps:
        cells += [md(f"## {title}"), code(src)]
    cells.append(md("""
## Interpretation guardrails
* Report AUPRC and recall at a fixed, validation-chosen FPR rather than accuracy: all transaction sets are highly imbalanced.
* PaySim is simulated; its results are reported separately and never mixed with real-data results.
* The IEEE-CIS identity table is *naturally* missing for most transactions: this is the setting where evidence gating is meaningful.
* If the proposed model does not beat the strongest baseline (chosen on **validation** AUPRC), the paired bootstrap says so
  and the paper reports it as a negative / neutral result.
"""))
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                        "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    return nb


def execute(nb, workdir: Path):
    """Minimal top-to-bottom executor (no Jupyter kernel needed): runs every code cell in one
    namespace, captures stdout and the repr of the last expression, and stores them as outputs."""
    # Execute in the real __main__ namespace (as a Jupyter kernel does) so that classes
    # defined in the notebook can be pickled (used to measure serialised model size).
    ns = vars(sys.modules["__main__"])
    os.chdir(workdir)
    n = 0
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        n += 1
        src = "".join(cell["source"])
        buf = io.StringIO()
        t0 = time.time()
        result = None
        try:
            import ast
            tree = ast.parse(src)
            last = tree.body[-1] if tree.body and isinstance(tree.body[-1], ast.Expr) else None
            if last is not None:
                tree.body = tree.body[:-1]
            with contextlib.redirect_stdout(buf):
                exec(compile(tree, f"<cell {n}>", "exec"), ns)
                if last is not None:
                    result = eval(compile(ast.Expression(last.value), f"<cell {n}>", "eval"), ns)
        except Exception:
            cell["outputs"] = [{"output_type": "error", "ename": "Error", "evalue": "see traceback",
                                "traceback": traceback.format_exc().splitlines()}]
            cell["execution_count"] = n
            print(buf.getvalue())
            print(traceback.format_exc())
            return False
        outs = []
        if buf.getvalue():
            outs.append({"output_type": "stream", "name": "stdout", "text": buf.getvalue().splitlines(True)})
        if result is not None:
            data = {"text/plain": repr(result).splitlines(True)}
            if hasattr(result, "_repr_html_") and not hasattr(result, "to_html"):
                data["text/html"] = result._repr_html_().splitlines(True)
            if hasattr(result, "to_html"):
                data["text/html"] = result.to_html(max_rows=60).splitlines(True)
            outs.append({"output_type": "execute_result", "execution_count": n, "metadata": {}, "data": data})
        cell["outputs"], cell["execution_count"] = outs, n
        print(f"cell {n} ok ({time.time() - t0:.1f}s)", flush=True)
    return True


import os  # noqa: E402

def main():
    import argparse as _ap, json as _json, sys as _sys
    from pathlib import Path as _P
    ap = _ap.ArgumentParser()
    ap.add_argument("--execute", default=None, help="quick|full: execute a copy in a scratch project")
    ap.add_argument("--data_dir", default="../Data_sets")
    ap.add_argument("--workdir", default=None)
    args = ap.parse_args()
    ex_mode, data_dir, workdir = args.execute, args.data_dir, args.workdir
    root = ROOT
    out = root / "notebooks" / "PhishCard_Full_Experiment.ipynb"
    nb = build("full", "../Data_sets")          # the distributed notebook keeps the default data path
    out.write_text(_json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print("written", out, "with", sum(c["cell_type"] == "code" for c in nb["cells"]), "code cells")
    if ex_mode:
        target = root / "notebooks" / f"PhishCard_Full_Experiment_executed_{ex_mode}.ipynb"
        nbx = build(ex_mode, data_dir)
        ok = execute(nbx, _P(workdir))           # runs in __main__: keep only locals after this line
        target.write_text(_json.dumps(nbx, indent=1, ensure_ascii=False), encoding="utf-8")
        print("executed copy ->", target, "| success:", ok)
        _sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
