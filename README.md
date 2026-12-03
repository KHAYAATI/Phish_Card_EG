# PhishCard-EG

**An auditable evidence-gated pipeline for phishing and payment-card fraud detection under missing evidence and temporal shift**

Code, notebook, results, figures and manuscript accompanying the article submitted to *Results in Engineering* (Elsevier).

**Authors:** Mohamed Khayati · Mohamed Bensalih · Rachid Bourigue · Driss Ait Omar · Mohamed Baslam
Faculty of Sciences and Techniques (FST) Béni Mellal, Sultan Moulay Slimane University, Morocco
**Contact:** mohamed.khayati@usms.ac.ma

---

## Contents

1. [Overview](#1-overview)
2. [Datasets: sources, licences and placement](#2-datasets-sources-licences-and-placement)
3. [Repository layout](#3-repository-layout)
4. [Installation](#4-installation)
5. [Running the experiments](#5-running-the-experiments)
6. [Evaluation protocol (leakage prevention)](#6-evaluation-protocol-leakage-prevention)
7. [Main results](#7-main-results)
8. [Reproducibility](#8-reproducibility)
9. [Limitations](#9-limitations)
10. [Citation](#10-citation)

---

## 1. Overview

Card-targeted phishing and payment fraud must often be detected on **incomplete evidence**: for example, a URL before the page loads, or a transaction without device identity. PhishCard-EG fuses per-group encoders through an **evidence gate**:

$$g_m = \frac{a_m\, e^{s_m}}{\sum_j a_j\, e^{s_j}}, \qquad s_m = \theta_{m0} + \theta_{m1}\,|\ell_m|, \qquad z = \sum_m g_m\,\alpha_m\,\ell_m + \beta$$

Here $a_m \in \{0,1\}$ indicates whether evidence group $m$ is present, so the gate is **exactly zero for absent evidence**. **EG-J** adds a joint GBDT branch trained with modality dropout. On top of the model, the pipeline adds:

- Platt calibration and a three-tier decision policy (warning / analyst review) at validation-frozen FPR targets;
- leakage-audited splits (duplicate-aware or chronological), 5 seeds, paired bootstrap tests with Holm correction;
- operational-reliability analyses under temporal shift: realised FPR with Wilson intervals, split-conformal re-thresholding, prior-shift correction, PSI / alarm-rate drift monitoring;
- explanation analyses: exact modality Shapley values without imputation, deletion faithfulness, and a depth-3 rule surrogate of the policy.

> **Scope, stated plainly.** The phishing corpora and the transaction corpora are **unpaired**. No row of one dataset is ever joined with a row of another, and phishing-to-payment linkage (Task C) is **not evaluated**. Fusion is applied only to evidence groups observed on the *same* row: the four UCI feature families, three SMS views, and three IEEE-CIS modalities (identity is naturally missing for most transactions).

---

## 2. Datasets: sources, licences and placement

The raw datasets are **not redistributed** in this repository; their licences and terms of use do not allow it. Download them from the original sources below.

| # | Dataset | Role | Files expected | Source (official link) | Reference |
|---|---|---|---|---|---|
| 1 | **UCI Phishing Websites** | phishing (URL / page features) | `Training Dataset.arff` (+ `.old.arff`, `Phishing Websites Features.docx`) | https://archive.ics.uci.edu/dataset/327/phishing+websites · DOI [10.24432/C51W2X](https://doi.org/10.24432/C51W2X) | Mohammad, Thabtah & McCluskey (2012, 2014) |
| 2 | **UCI SMS Spam Collection** | phishing / smishing text | `SMSSpamCollection`, `readme` | https://archive.ics.uci.edu/dataset/228/sms+spam+collection · DOI [10.24432/C5CC84](https://doi.org/10.24432/C5CC84) | Almeida, Gómez Hidalgo & Yamakami (2011) |
| 3 | **ULB Credit Card Fraud** | card-transaction fraud | `creditcard.csv` | https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud (DbCL v1.0) | Dal Pozzolo et al. (2015, 2018) |
| 4 | **IEEE-CIS Fraud Detection** | card-not-present fraud, with transaction + identity modalities | `train_transaction.csv`, `train_identity.csv` (test files are unlabelled and unused) | https://www.kaggle.com/competitions/ieee-fraud-detection/data (accept the competition rules first) | IEEE-CIS & Vesta Corporation (2019) |
| 5 | **PaySim** | synthetic mobile-money fraud | `PS_20174392719_1491204439457_log.csv` | https://www.kaggle.com/datasets/ealaxi/paysim1 | Lopez-Rojas, Elmir & Axelsson (2016) |

Bibliographic references (also in [`paper/references.bib`](paper/references.bib)):

- R. M. Mohammad, F. Thabtah, L. McCluskey. *Predicting phishing websites based on self-structuring neural network.* Neural Computing and Applications 25(2):443–458, 2014. https://doi.org/10.1007/s00521-013-1490-z
- T. A. Almeida, J. M. Gómez Hidalgo, A. Yamakami. *Contributions to the study of SMS spam filtering: new collection and results.* ACM DocEng 2011. https://doi.org/10.1145/2034691.2034742
- A. Dal Pozzolo, O. Caelen, R. A. Johnson, G. Bontempi. *Calibrating probability with undersampling for unbalanced classification.* IEEE SSCI 2015, pp. 159–166. https://doi.org/10.1109/SSCI.2015.33
- A. Dal Pozzolo, G. Boracchi, O. Caelen, C. Alippi, G. Bontempi. *Credit card fraud detection: a realistic modeling and a novel learning strategy.* IEEE TNNLS 29(8):3784–3797, 2018. https://doi.org/10.1109/TNNLS.2017.2736643
- E. A. Lopez-Rojas, A. Elmir, S. Axelsson. *PaySim: a financial mobile money simulator for fraud detection.* 28th European Modeling and Simulation Symposium (EMSS), 2016.

### Where to place the files

Put every file in **one folder** (by default `Data_sets/`, next to the project folder), then point `data_dir` in `config.yaml` to it:

```
Card_Phish/
├── Data_sets/                                  ← raw data (never committed)
│   ├── Training Dataset.arff
│   ├── .old.arff
│   ├── Phishing Websites Features.docx
│   ├── SMSSpamCollection
│   ├── readme
│   ├── creditcard.csv
│   ├── train_transaction.csv
│   ├── train_identity.csv
│   └── PS_20174392719_1491204439457_log.csv
└── PhishCard_Project_final/                    ← this repository
    └── config.yaml   →   data_dir: "../Data_sets"
```

Notes:

- Kaggle zip archives (`train_test_transaction.zip`, `PS_20174392719_1491204439457_log.zip`) can stay zipped. The notebook extracts only the CSV files it needs.
- `Training_Dataset.arff` is accepted as well as `Training Dataset.arff`. If Windows hides extensions, the file displayed as `.old` must be named `.old.arff`.
- The first pipeline step lists any missing file together with its source URL.
- Checksums (SHA-256 / MD5), sizes, row and column counts of the files actually used are recorded in [`manifests/raw_manifest.csv`](manifests/). Compare them to verify that you downloaded the same version. The expected MD5 of `creditcard.csv` is `e90efcb83d69faf99fcab8b0255024de`.

---

## 3. Repository layout

```
├── README.md                 this file
├── CITATION.cff              how to cite
├── config.yaml               data path, mode, seeds, compute profile, dataset registry
├── requirements.txt          dependencies (minimum versions)
├── requirements-lock.txt     exact versions used
├── notebooks/
│   ├── PhishCard_Full_Experiment.ipynb                 full pipeline, self-contained
│   └── PhishCard_Full_Experiment_executed_quick.ipynb  executed example (quick mode)
├── src/phishcard/            Python package
│   ├── data.py  splits.py  leakage.py        loading, splits, leakage audits
│   ├── models.py  fusion.py  experiments.py  baselines, evidence gate, EG-J
│   ├── metrics.py  stats.py                  metrics, bootstrap, Holm
│   ├── explain.py  analysis.py               explanations, operational analyses
│   ├── pipeline.py  pipeline_extra.py        step orchestration
│   └── report.py  manifest.py  utils.py      figures, tables, manifests
├── scripts/
│   ├── run_all.py            command-line driver (step by step, seed by seed)
│   ├── run_full_chain.sh     the sequence that produced the main results
│   ├── run_revision.sh       operational and explanation analyses
│   ├── compare_runs.py       compares two independent runs
│   └── build_notebook.py     regenerates the notebook from src/
├── tests/test_core.py        unit tests (pytest)
├── data/processed/           split indices (.npy) per dataset / seed / partition
├── manifests/                raw and derived manifests, environment
├── results/                  per-seed results, statistics, audits, tables/ (CSV)
├── figures/                  all figures (PDF + PNG, 300 dpi)
└── paper/                    LaTeX manuscript (Elsevier CAS template), bibliography
```

---

## 4. Installation

Python ≥ 3.11. CPU only; no GPU required.

**Windows (PowerShell)**

```powershell
cd PhishCard_Project_final
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-lock.txt
```

**Linux / macOS**

```bash
cd PhishCard_Project_final
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt
```

---

## 5. Running the experiments

### Option A: notebook

Open `notebooks/PhishCard_Full_Experiment.ipynb`. In the first cell, set `DATA_DIR`, `MODE = "full"` and `PROFILE = "paper"`, then choose **Run All**.

### Option B: command line

```bash
python -m pytest -q tests                      # unit tests
python scripts/run_all.py --mode quick         # smoke test (a few minutes)
python scripts/run_all.py --mode full          # full results (paper)
bash scripts/run_revision.sh                   # operational and explanation analyses
python paper/make_paper_assets.py              # LaTeX tables and macros from results/
```

Long steps can be resumed seed by seed, for example `python scripts/run_all.py --mode full --steps ieee --seeds 3`.

### Modes and profiles

| Setting | Meaning |
|---|---|
| `mode: quick` | subsampled transactions, 1 seed: a smoke test only |
| `mode: full` | all rows, 5 seeds: the results reported in the paper |
| `profile: paper` | writes to `results/`, `figures/`, `manifests/` |
| `profile: extended` | 10 seeds, 2,000 bootstrap resamples, 500 RF trees; writes to `results_extended/` |

### Compute

Threads are set to *logical CPUs − 2* by default; override with `N_THREADS` (notebook) or the `PHISHCARD_N_JOBS` environment variable. Peak RAM is about 4.5 GB (IEEE-CIS), and 16 GB is comfortable.

---

## 6. Evaluation protocol (leakage prevention)

- **UCI Phishing**: 47.7% of rows are exact feature-vector duplicates, some with conflicting labels. Splits are therefore duplicate-aware and stratified, with groups formed by identical feature vectors. `results/uci_duplicate_leakage.csv` quantifies the inflation a naive split would cause.
- **SMS**: same protocol, with groups formed by identical normalised text.
- **ULB / IEEE-CIS / PaySim**: chronological 70/15/15 split by `Time` / `TransactionDT` / `step`; no timestamp is split across partitions.
- Each validation block is divided into `val_fit` (fusion and stacking) and `val_cal` (Platt calibration and every threshold). The test set is evaluated once per seed.
- All preprocessing (encoding, imputation, scaling) is fitted on training rows only.
- **PaySim**: identifiers, `isFlaggedFraud` and the post-event balances are excluded. A separately labelled run *with* post-event balances measures that leakage.
- **IEEE-CIS**: the Kaggle test files are unlabelled and are not used.

---

## 7. Main results

Results are from the reference run: mean over 5 seeds, test AUPRC. Full tables are in `results/tables/` and in the paper.

| Dataset | EG-J (proposed) | Strongest baseline on test | Remark |
|---|---|---|---|
| UCI Phishing | 0.991 ± 0.003 | 0.992 (HGB + modality dropout) | on par |
| SMS | 0.990 ± 0.003 | 0.992 (stacking) | on par |
| IEEE-CIS | **0.532 ± 0.003** | 0.528 (HGB + modality dropout) | best model |
| IEEE-CIS, random evidence loss | **0.484** | 0.469 (HGB + modality dropout) | most robust model |

Further findings:

- **Gate alone.** The evidence gate without the joint branch yields no measurable gain. This negative result is reported in the paper.
- **Drift.** A 1% FPR target frozen on validation became 1.34% on IEEE-CIS test data. The alarm rate tracked this drift, whereas score-distribution PSI did not.
- **Dataset audits.** PaySim fraud is nearly separable before authorisation: random forest test AUPRC is 0.9996 without post-event balances.

---

## 8. Reproducibility

- Seeds, split indices, checksums and the software environment are recorded in `data/processed/` and `manifests/`.
- An **independent full run** on Windows 11 (Intel i5-14500, 16 GB RAM) reproduced the reference results. Over 1,490 compared results, the largest AUPRC difference was 0.0028 (logistic regression on IEEE-CIS), and no significance verdict changed. See `reproduction/` and `results/tables/t19_reproduction.csv`, or run `python scripts/compare_runs.py`.
- Nothing was tuned on test data.

---

## 9. Limitations

- The corpora are unpaired, so no end-to-end phishing-to-payment linkage is evaluated.
- The UCI and SMS corpora are old and small. PaySim is synthetic.
- No deep sequence or graph encoders are used (CPU-only design).
- Split-conformal re-thresholding reduces, but cannot guarantee, the FPR target under continuing drift.

The complete list of limitations is in the *Limitations* section of the paper.

---

## 10. Citation

If you use this code, please cite the article (see [`CITATION.cff`](CITATION.cff)):

```bibtex
@misc{khayati2026phishcardeg,
  author = {Mohamed Khayati and Mohamed Bensalih and Rachid Bourigue and Driss {Ait Omar} and Mohamed Baslam},
  title  = {{PhishCard-EG}: an auditable evidence-gated pipeline for phishing and payment-card fraud detection},
  year   = {2026},
  note   = {Manuscript submitted to Results in Engineering},
  url    = {https://github.com/KHAYAATI/Phish_Card_EG}
}
```

Please also cite the original datasets (Section 2).

Related work by the authors:

- M. Khayati et al. *ADAPT-PHISH: Leakage-audited cross-corpus evaluation of phishing URL detectors and a negative result on evidence-gated adaptation.* IEEE Access, 2026. https://doi.org/10.1109/ACCESS.2026.3756543
- R. Bourigue, D. Ait Omar, M. Khayati, H. Zougagh. *Combating modern smishing: a deep learning framework leveraging hybrid CNN-LSTM and attention mechanisms.* International Journal of Information Technology, 2025. https://doi.org/10.1007/s41870-025-03013-x

## Licence

No licence has been chosen yet; until one is added, all rights are reserved by the authors. The datasets remain under their original licences.
