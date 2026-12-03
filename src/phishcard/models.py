"""Baseline classifiers and modality encoders (CPU-only, scikit-learn).

The gradient-boosting baseline is scikit-learn's HistGradientBoostingClassifier (a
LightGBM-style histogram GBDT). LightGBM/XGBoost were not available in the build
environment and are therefore not used; this keeps the notebook dependency-light.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

EPS = 1e-6


def safe_logit(p):
    return logit(np.clip(p, EPS, 1 - EPS))


def n_jobs() -> int:
    """Worker count for parallel estimators (PHISHCARD_N_JOBS, set by the notebook / run_all; -1 = all cores)."""
    import os
    try:
        return int(os.environ.get("PHISHCARD_N_JOBS", "-1"))
    except ValueError:
        return -1


class TabularPreprocessor:
    """Fit on training rows only: categorical columns -> integer codes over the categories
    observed in training (unknown or missing -> NaN); medians and scales for linear models.
    ``rows`` selects rows positionally without materialising a full DataFrame copy."""

    def __init__(self, columns, categorical=(), linear_stats=True):
        self.columns = list(columns)
        self.categorical = [c for c in categorical if c in self.columns]
        self.linear_stats = linear_stats

    @staticmethod
    def _col(X, c, rows):
        v = X[c]
        return v if rows is None else v.iloc[rows]

    def fit(self, X: pd.DataFrame, rows=None):
        self.cats = {}
        for c in self.categorical:
            v = self._col(X, c, rows)
            if isinstance(v.dtype, pd.CategoricalDtype):
                present = np.unique(v.cat.codes.values[v.cat.codes.values >= 0])
                self.cats[c] = v.cat.categories[present]
            else:
                self.cats[c] = pd.Index(sorted(v.dropna().astype(str).unique()))
        p = len(self.columns)
        self.median = np.zeros(p, dtype=np.float32)
        self.mu = np.zeros(p, dtype=np.float32)
        self.sd = np.ones(p, dtype=np.float32)
        if self.linear_stats:  # medians / scales only needed by linear models; computed in
            Z = self.transform(X, rows)  # column blocks to bound peak memory on wide data
            for s0 in range(0, p, 64):
                z = Z[:, s0:s0 + 64]
                med = np.nanmedian(z, axis=0)
                med = np.where(np.isnan(med), 0.0, med).astype(np.float32)
                zi = np.where(np.isnan(z), med, z)
                self.median[s0:s0 + 64] = med
                self.mu[s0:s0 + 64] = zi.mean(0)
                self.sd[s0:s0 + 64] = zi.std(0) + 1e-6
            del Z
        self.cat_mask = np.array([c in self.categorical for c in self.columns])
        return self

    def _codes(self, v: pd.Series, c) -> np.ndarray:
        cats = pd.Index(self.cats[c])
        if isinstance(v.dtype, pd.CategoricalDtype):
            # map the series' own categories onto the training categories (-1 = unseen)
            m = np.append(cats.get_indexer(v.cat.categories), -1)
            raw = v.cat.codes.to_numpy()
            idx = m[np.where(raw >= 0, raw, len(m) - 1)]
        else:
            idx = cats.get_indexer(v.astype("string"))
        codes = idx.astype(np.float32)
        codes[codes < 0] = np.nan
        return codes

    def transform(self, X: pd.DataFrame, rows=None) -> np.ndarray:
        n = len(X) if rows is None else len(rows)
        Z = np.empty((n, len(self.columns)), dtype=np.float32)
        pos = {c: i for i, c in enumerate(self.columns)}
        num = [c for c in self.columns if c not in self.categorical]
        for s0 in range(0, len(num), 64):  # column blocks: no full-width temporary copy
            blk = num[s0:s0 + 64]
            sub = X[blk] if rows is None else X[blk].iloc[rows]
            Z[:, [pos[c] for c in blk]] = sub.to_numpy(dtype=np.float32, na_value=np.nan)
        for c in self.categorical:
            Z[:, pos[c]] = self._codes(self._col(X, c, rows), c)
        return Z

    def transform_linear(self, X: pd.DataFrame, rows=None) -> np.ndarray:
        Z = self.transform(X, rows)
        nan = np.isnan(Z)
        Z[nan] = np.broadcast_to(self.median, Z.shape)[nan]
        Z -= self.mu
        Z /= self.sd
        return Z


class TabularModel:
    """kind in {'lr', 'rf', 'hgb'} on a fixed column subset.

    Categorical columns are integer-coded (training categories) and treated as ordinal
    numeric inputs by all tree models (native categorical splitting is not used: it makes
    float64 copies of very wide matrices)."""

    def __init__(self, kind, columns, categorical=(), seed=0, params=None, max_lr_rows=200_000,
                 max_rf_rows=200_000):
        self.kind, self.columns, self.categorical, self.seed = kind, list(columns), categorical, seed
        self.params = params or {}
        self.max_lr_rows, self.max_rf_rows = max_lr_rows, max_rf_rows
        self.backend = kind

    def _subsample(self, n, cap, y):
        if n <= cap:
            return np.arange(n)
        rng = np.random.RandomState(self.seed)
        pos = np.where(y == 1)[0]
        neg = np.where(y == 0)[0]
        k = cap - len(pos)
        return np.sort(np.concatenate([pos, rng.choice(neg, max(k, 0), replace=False)])) \
            if k > 0 else np.sort(rng.choice(n, cap, replace=False))

    def fit(self, X: pd.DataFrame, y: np.ndarray, rows=None, aug_rows=None, aug_avail=None,
            modalities=None):
        """Fit on X (all rows) or on positional ``rows`` of X (``y`` aligned with ``rows``).
        Optional modality-dropout augmentation: rows ``aug_rows`` are appended with the
        features of every modality k where ``aug_avail[:, k] == 0`` set to missing."""
        self.pre = TabularPreprocessor(self.columns, self.categorical,
                                       linear_stats=(self.kind == "lr")).fit(X, rows)
        self.prior_correction = 0.0
        n = len(X) if rows is None else len(rows)
        if self.kind == "lr":
            idx = self._subsample(n, self.max_lr_rows, y)
            sel = idx if rows is None else np.asarray(rows)[idx]
            Z = self.pre.transform_linear(X, sel)
            self.model = LogisticRegression(C=self.params.get("C", 1.0), max_iter=3000)
            self.model.fit(Z, y[idx])
            self.prior_correction = self._prior_shift(y, y[idx])
            return self
        if self.kind == "hgb":
            return self._fit_hgb_lowmem(X, y, rows, n, aug_rows, aug_avail, modalities)
        if aug_rows is not None:
            raise NotImplementedError("modality-dropout augmentation is only used with kind='hgb'")
        Z = self.pre.transform(X, rows)
        if self.kind == "rf":
            Z[np.isnan(Z)] = -999.0
            ms = min(1.0, self.max_rf_rows / len(Z))
            self.model = RandomForestClassifier(
                n_estimators=self.params.get("n_estimators", 300), min_samples_leaf=2,
                max_features="sqrt", n_jobs=n_jobs(), random_state=self.seed,
                max_samples=ms if ms < 1.0 else None)
            self.model.fit(Z, y)
        else:
            raise ValueError(self.kind)
        return self

    def _make_hgb(self):
        return HistGradientBoostingClassifier(
            max_iter=self.params.get("max_iter", 300), learning_rate=self.params.get("lr", 0.06),
            max_leaf_nodes=31, l2_regularization=1.0, early_stopping=True,
            validation_fraction=0.1, n_iter_no_change=30, random_state=self.seed)

    def _fit_hgb_lowmem(self, X, y, rows, n, aug_rows, aug_avail, modalities):
        """Identical to HistGradientBoostingClassifier(early_stopping=True,
        validation_fraction=0.1).fit(Z, y) but without materialising Z and its internal
        train/validation copies: the same stratified split (same seed derivation as
        scikit-learn) is computed on row indices, and the float64 train and validation
        matrices are filled block by block. Optional modality-dropout augmentation appends
        ``aug_rows`` with the features of dropped modalities set to missing."""
        from sklearn.model_selection import train_test_split
        from sklearn.utils import check_random_state
        model = self._make_hgb()
        seed_ = check_random_state(self.seed).randint(np.iinfo(np.uint32).max, dtype="u8")
        n_aug = 0 if aug_rows is None else len(aug_rows)
        tr_idx, va_idx = train_test_split(np.arange(n + n_aug), test_size=model.validation_fraction,
                                          stratify=y, random_state=seed_)
        src_rows = np.arange(n) if rows is None else np.asarray(rows)
        if n_aug:
            src_rows = np.concatenate([src_rows, np.asarray(aug_rows)])
            drop = np.zeros((n + n_aug, len(modalities)), dtype=bool)
            drop[n:] = aug_avail == 0
        pos = {c: i for i, c in enumerate(self.columns)}
        mod_cols = [[pos[c] for c in cols if c in pos] for cols in modalities.values()] if n_aug else []

        def build(idx):
            out = np.empty((len(idx), len(self.columns)), dtype=np.float64)
            for s0 in range(0, len(idx), 100_000):
                part = idx[s0:s0 + 100_000]
                Zb = self.pre.transform(X, src_rows[part])
                if n_aug:
                    for k, ci in enumerate(mod_cols):
                        off = np.where(drop[part, k])[0]
                        if len(off) and ci:
                            Zb[np.ix_(off, ci)] = np.nan
                out[s0:s0 + len(part)] = Zb
            return out
        X_tr, X_va = build(tr_idx), build(va_idx)
        model.fit(X_tr, y[tr_idx], X_val=X_va, y_val=y[va_idx])
        self.model = model
        return self

    @staticmethod
    def _prior_shift(y_full, y_sub):
        """Logit offset that undoes class-ratio change caused by negative subsampling."""
        p, q = y_full.mean(), y_sub.mean()
        if p in (0, 1) or q in (0, 1):
            return 0.0
        return float(np.log(p / (1 - p)) - np.log(q / (1 - q)))

    def predict_logit(self, X: pd.DataFrame) -> np.ndarray:
        if self.kind == "lr":
            Z = self.pre.transform_linear(X)
            return self.model.decision_function(Z) + self.prior_correction
        Z = self.pre.transform(X)
        if self.kind == "rf":
            Z[np.isnan(Z)] = -999.0
            return safe_logit(self.model.predict_proba(Z)[:, 1])
        return self.model.decision_function(Z.astype(np.float64))

    def predict_proba(self, X):
        return 1 / (1 + np.exp(-self.predict_logit(X)))


class TextModel:
    """TF-IDF + logistic regression on one text column."""

    def __init__(self, analyzer="word", seed=0, column="text"):
        self.analyzer, self.seed, self.column = analyzer, seed, column
        self.kind = f"tfidf_{analyzer}_lr"

    def fit(self, X, y, rows=None, **_):
        if rows is not None:
            X = X.iloc[rows]
        if self.analyzer == "word":
            vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        else:
            vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)
        self.model = make_pipeline(vec, LogisticRegression(C=10.0, max_iter=3000))
        self.model.fit(X[self.column], y)
        return self

    def predict_logit(self, X):
        return self.model.decision_function(X[self.column])

    def predict_proba(self, X):
        return 1 / (1 + np.exp(-self.predict_logit(X)))

    def top_terms(self, k=15):
        vec, lr = self.model[0], self.model[-1]
        names = np.array(vec.get_feature_names_out())
        w = lr.coef_.ravel()
        o = np.argsort(w)
        return {"spam": list(zip(names[o[-k:]][::-1], w[o[-k:]][::-1].round(3))),
                "ham": list(zip(names[o[:k]], w[o[:k]].round(3)))}


def make_encoder(dataset_name, modality, columns, categorical, seed, kind="hgb", params=None):
    if dataset_name.startswith("sms") and modality in ("word_tfidf", "char_tfidf"):
        return TextModel("word" if modality == "word_tfidf" else "char", seed)
    return TabularModel(kind, columns, categorical, seed, params)
