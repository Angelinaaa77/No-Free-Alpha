"""One CV routine for every model, so all comparisons use the same folds and the same metric."""

import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline

from data import PROCESSED, SEED, make_folds
from preprocess import make_linear_preprocessor


class ExtSourceMean(BaseEstimator, ClassifierMixin):
    """No-training rule: risk = minus the average of the three external credit scores.
    Shows how far a model gets beyond the scores the bureau already provides."""

    COLS = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        self.fill_ = X[self.COLS].mean(axis=1).median()  # for rows with all three scores missing
        return self

    def predict_proba(self, X):
        risk = -X[self.COLS].mean(axis=1).fillna(self.fill_).to_numpy()
        p = 1 / (1 + np.exp(-risk))  # monotone map into (0, 1); only the ranking matters for AUC
        return np.c_[1 - p, p]


def logistic_regression(num_cols, cat_cols, C=1.0):
    """Preprocessing + L2 logistic regression in one pipeline (refit inside every fold)."""
    return make_pipeline(
        make_linear_preprocessor(num_cols, cat_cols),
        LogisticRegression(C=C, max_iter=2000, random_state=SEED),
    )


def lightgbm_default():
    """LightGBM with library defaults (100 trees, learning rate 0.1, 31 leaves)."""
    return lgb.LGBMClassifier(random_state=SEED, verbose=-1)


def lightgbm_fixed():
    """Fixed, untuned LightGBM used as the measuring stick for feature engineering.
    Enough trees for hundreds of features; no early stopping, which would peek at the validation fold.
    Each tree sees half the features, so many weak features cannot crowd out the strong ones."""
    return lgb.LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=31, colsample_bytree=0.5,
                              random_state=SEED, verbose=-1)


def run_cv(name, model, X, y, folds=None):
    """Fit a fresh copy of `model` on each training fold and score the held-out fold.
    Returns a dict with fold AUCs, overall out-of-fold (OOF) AUC, OOF predictions and fit time."""
    folds = folds or make_folds(y)
    oof = np.full(len(y), np.nan)
    fold_aucs = []
    start = time.time()
    for tr, va in folds:
        m = clone(model).fit(X.iloc[tr], y.iloc[tr])
        oof[va] = m.predict_proba(X.iloc[va])[:, 1]
        fold_aucs.append(roc_auc_score(y.iloc[va], oof[va]))
    result = {
        "model": name,
        "cv_auc_mean": np.mean(fold_aucs),
        "cv_auc_std": np.std(fold_aucs),
        "oof_auc": roc_auc_score(y, oof),
        "fold_aucs": fold_aucs,
        "fit_seconds": time.time() - start,
        "oof": oof,
    }
    print(f"{name:28s} CV AUC {result['cv_auc_mean']:.4f} ± {result['cv_auc_std']:.4f}  "
          f"({result['fit_seconds']:.0f}s)")
    return result


def summarize(results):
    """Results table: one row per model, folds as columns."""
    rows = []
    for r in results:
        row = {k: r[k] for k in ("model", "cv_auc_mean", "cv_auc_std", "oof_auc", "fit_seconds")}
        row.update({f"fold_{i + 1}": a for i, a in enumerate(r["fold_aucs"])})
        rows.append(row)
    return pd.DataFrame(rows)


def save_oof(result, ids):
    """Store OOF predictions (regenerable, so kept out of git) for evaluation in Stage 7."""
    PROCESSED.mkdir(parents=True, exist_ok=True)
    path = PROCESSED / f"oof_{result['model'].lower().replace(' ', '_')}.parquet"
    pd.DataFrame({"SK_ID_CURR": ids.values, "oof": result["oof"]}).to_parquet(path, index=False)
    return path
