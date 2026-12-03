"""Dataset-specific loaders. Each loader returns a ``Dataset`` with features, target,
optional time column, optional group ids (for duplicate-aware splitting), and the
modality (evidence-group) definition used by the fusion models.

No row from one dataset is ever joined with a row from another dataset: public
phishing corpora and transaction corpora are unpaired.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import arff

# ----------------------------------------------------------------------------
# UCI Phishing Websites: evidence groups follow the official feature document
# ("Phishing Websites Features.docx"), which defines four feature families.
# ----------------------------------------------------------------------------
UCI_GROUPS = {
    "address_bar": [
        "having_IP_Address", "URL_Length", "Shortining_Service", "having_At_Symbol",
        "double_slash_redirecting", "Prefix_Suffix", "having_Sub_Domain", "SSLfinal_State",
        "Domain_registeration_length", "Favicon", "port", "HTTPS_token",
    ],
    "abnormal": [
        "Request_URL", "URL_of_Anchor", "Links_in_tags", "SFH", "Submitting_to_email",
        "Abnormal_URL",
    ],
    "html_js": ["Redirect", "on_mouseover", "RightClick", "popUpWidnow", "Iframe"],
    "domain_reputation": [
        "age_of_domain", "DNSRecord", "web_traffic", "Page_Rank", "Google_Index",
        "Links_pointing_to_page", "Statistical_report",
    ],
}


@dataclass
class Dataset:
    name: str
    X: pd.DataFrame
    y: np.ndarray
    time: np.ndarray | None = None
    groups: np.ndarray | None = None
    modalities: dict = field(default_factory=dict)
    categorical: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)


def find_file(data_dir: str | Path, candidates: list[str]) -> Path:
    """Return the first existing candidate file name, else raise a helpful error."""
    data_dir = Path(data_dir)
    for c in candidates:
        p = data_dir / c
        if p.exists():
            return p
    raise FileNotFoundError(
        f"None of {candidates} found in {data_dir.resolve()}. "
        "Check DATA_DIR in config.yaml / the first notebook cell, and the file names "
        "listed in README.md (section 'Expected data files')."
    )


def read_arff(path: Path) -> pd.DataFrame:
    data, _ = arff.loadarff(path)
    df = pd.DataFrame(data)
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].map(lambda v: v.decode("ascii") if isinstance(v, bytes) else v).astype(int)
    return df


# --------------------------------- UCI ------------------------------------
def load_uci(data_dir) -> Dataset:
    path = find_file(data_dir, ["Training Dataset.arff", "Training_Dataset.arff"])
    df = read_arff(path)
    # Label convention verified empirically (SSLfinal_State=-1 -> 86% Result=-1) and
    # by the dataset documentation: Result = -1 is phishing, 1 is legitimate.
    y = (df["Result"].values == -1).astype(int)
    X = df.drop(columns="Result").astype(np.int8)
    # Group id = identical feature vector. Identical vectors must never be split
    # across train/validation/test (47.7% of rows are exact feature duplicates).
    groups = pd.util.hash_pandas_object(X, index=False).values
    return Dataset("uci_phishing", X, y, None, groups, dict(UCI_GROUPS), [],
                   {"file": path.name, "label": "1 = phishing (Result == -1)"})


# --------------------------------- SMS ------------------------------------
URL_RE = re.compile(r"(?:https?://|www\.|\b\w+\.(?:com|net|org|co\.uk|biz|info)\b)", re.I)
PHONE_RE = re.compile(r"\b0?\d{5,}\b")
MONEY_RE = re.compile(r"(?:£|\$|€|\bpounds?\b|\bcash\b|\bprize\b)", re.I)
# Lexicon used ONLY for a descriptive, non-ground-truth sub-analysis of messages
# that mention banking / card / credential vocabulary.
FIN_LEXICON = re.compile(
    r"\b(?:bank|banking|card|credit|debit|account|acct|pin|password|verify|verification|"
    r"security|secure|login|log in|payment|paypal|visa|mastercard|otp|code)\b", re.I)


def sms_structural_features(text: pd.Series) -> pd.DataFrame:
    t = text.fillna("")
    f = pd.DataFrame({
        "n_chars": t.str.len(),
        "n_words": t.str.split().str.len(),
        "n_digits": t.str.count(r"\d"),
        "n_upper": t.str.count(r"[A-Z]"),
        "n_excl": t.str.count("!"),
        "has_url": t.str.contains(URL_RE).astype(int),
        "has_phone": t.str.contains(PHONE_RE).astype(int),
        "has_money": t.str.contains(MONEY_RE).astype(int),
        "fin_terms": t.str.count(FIN_LEXICON),
    })
    f["digit_ratio"] = f["n_digits"] / f["n_chars"].clip(lower=1)
    f["upper_ratio"] = f["n_upper"] / f["n_chars"].clip(lower=1)
    return f


def load_sms(data_dir) -> Dataset:
    path = find_file(data_dir, ["SMSSpamCollection", "SMSSpamCollection.txt"])
    rows = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            lab, _, txt = line.partition("\t")
            rows.append((lab.strip(), txt))
    df = pd.DataFrame(rows, columns=["label", "text"])
    assert set(df.label) <= {"ham", "spam"}, set(df.label)
    y = (df.label == "spam").astype(int).values
    norm = df.text.str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    groups = pd.util.hash_pandas_object(norm, index=False).values
    X = pd.concat([df[["text"]], sms_structural_features(df.text)], axis=1)
    mods = {"word_tfidf": ["text"], "char_tfidf": ["text"],
            "structure": [c for c in X.columns if c != "text"]}
    return Dataset("sms_spam", X, y, None, groups, mods, [],
                   {"file": path.name, "label": "1 = spam (NOT bank phishing)",
                    "fin_lexicon_mask": df.text.str.contains(FIN_LEXICON).values})


# --------------------------------- ULB ------------------------------------
def load_ulb(data_dir) -> Dataset:
    path = find_file(data_dir, ["creditcard.csv"])
    df = pd.read_csv(path, dtype={"Class": str})
    df["Class"] = df["Class"].str.replace('"', "").astype(int)
    y = df["Class"].values
    t = df["Time"].values
    X = df.drop(columns=["Class"]).astype(np.float32)  # Time kept: elapsed seconds
    X = X.drop(columns=["Time"])  # used only for chronological splitting
    return Dataset("ulb_ccfraud", X, y, t, None, {"transaction": list(X.columns)}, [],
                   {"file": path.name})


# ------------------------------- IEEE-CIS ---------------------------------
def _ieee_dtypes(path, keep_int=("TransactionID", "TransactionDT", "isFraud")):
    """Infer a memory-lean dtype map from the first rows: numeric -> float32, text -> category."""
    head = pd.read_csv(path, nrows=5000)
    dt = {}
    for c in head.columns:
        if c in keep_int:
            dt[c] = np.int64
        elif pd.api.types.is_numeric_dtype(head[c]):
            dt[c] = np.float32
        else:
            dt[c] = "category"
    return dt


def load_ieee(data_dir, nrows: int | None = None) -> Dataset:
    tpath = find_file(data_dir, ["train_transaction.csv"])
    ipath = find_file(data_dir, ["train_identity.csv"])
    tr = pd.read_csv(tpath, nrows=nrows, dtype=_ieee_dtypes(tpath))
    idt = pd.read_csv(ipath, dtype=_ieee_dtypes(ipath))
    n_before = len(tr)
    idt["_has_identity"] = True
    df = tr.merge(idt, on="TransactionID", how="left", validate="one_to_one")
    del tr, idt
    assert len(df) == n_before, "identity join must not duplicate transactions"
    has_identity = df.pop("_has_identity").fillna(False).astype(bool).values
    y = df.pop("isFraud").values.astype(int)
    t = df.pop("TransactionDT").values
    ids = df.pop("TransactionID").values
    cat_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    for c in cat_cols:  # categories may differ between the two files: keep category dtype
        if not isinstance(df[c].dtype, pd.CategoricalDtype):
            df[c] = df[c].astype("category")
    df = df.copy()  # de-fragment
    from .utils import release_memory
    release_memory()
    v_cols = [c for c in df.columns if re.fullmatch(r"V\d+", c)]
    id_cols = [c for c in df.columns if c.startswith("id_") or c in ("DeviceType", "DeviceInfo")]
    core = [c for c in df.columns if c not in v_cols and c not in id_cols]
    mods = {"transaction_core": core, "vesta_V": v_cols, "identity_device": id_cols}
    return Dataset("ieee_cis", df, y, t, None, mods, cat_cols,
                   {"files": [tpath.name, ipath.name], "has_identity": has_identity,
                    "TransactionID": ids})


# -------------------------------- PaySim ----------------------------------
PAYSIM_POST_EVENT = ["newbalanceOrig", "newbalanceDest"]


def load_paysim(data_dir, include_post_event: bool = False, nrows: int | None = None,
                sample_frac: float | None = None, seed: int = 0) -> Dataset:
    path = find_file(data_dir, ["PS_20174392719_1491204439457_log.csv"])
    dtypes = {"step": np.int16, "type": "category", "amount": np.float64,
              "nameOrig": str, "oldbalanceOrg": np.float64, "newbalanceOrig": np.float64,
              "nameDest": str, "oldbalanceDest": np.float64, "newbalanceDest": np.float64,
              "isFraud": np.int8, "isFlaggedFraud": np.int8}
    df = pd.read_csv(path, dtype=dtypes, nrows=nrows)
    if sample_frac:  # quick mode: uniform row sample that keeps the full time range
        df = df.sample(frac=sample_frac, random_state=seed).sort_index().reset_index(drop=True)
    y = df["isFraud"].values.astype(int)
    t = df["step"].values
    X = pd.DataFrame({
        "hour_of_day": (df["step"] % 24).astype(np.int8),
        "amount": df["amount"].astype(np.float32),
        "oldbalanceOrg": df["oldbalanceOrg"].astype(np.float32),
        "oldbalanceDest": df["oldbalanceDest"].astype(np.float32),
        "amount_over_balance": (df["amount"] / df["oldbalanceOrg"].replace(0, np.nan)).astype(np.float32),
        "orig_zero_balance": (df["oldbalanceOrg"] == 0).astype(np.int8),
        "dest_is_merchant": df["nameDest"].str.startswith("M").astype(np.int8),
    })
    for k in df["type"].cat.categories:
        X[f"type_{k}"] = (df["type"] == k).astype(np.int8)
    if include_post_event:
        # Post-event quantities: known only AFTER the transaction is executed.
        X["newbalanceOrig"] = df["newbalanceOrig"].astype(np.float32)
        X["newbalanceDest"] = df["newbalanceDest"].astype(np.float32)
        X["errorBalanceOrig"] = (df["newbalanceOrig"] + df["amount"] - df["oldbalanceOrg"]).astype(np.float32)
        X["errorBalanceDest"] = (df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"]).astype(np.float32)
    meta = {"file": path.name, "isFlaggedFraud_sum": int(df["isFlaggedFraud"].sum()),
            "excluded": ["isFraud", "isFlaggedFraud", "nameOrig", "nameDest"]
            + ([] if include_post_event else PAYSIM_POST_EVENT)}
    return Dataset("paysim" + ("_with_post_event" if include_post_event else ""), X, y, t,
                   None, {"transaction": list(X.columns)}, [], meta)
