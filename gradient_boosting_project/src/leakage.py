"""Leakage checks: single-feature AUC, future-dated values in secondary tables, dev-vs-test shift."""

import lightgbm as lgb
from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from data import RAW, SEED, make_folds
from eda import DAYS_PLACEHOLDER

# Small model: enough to capture non-monotonic shapes and NaN, too small to overfit one column
_SMALL = dict(n_estimators=100, learning_rate=0.1, num_leaves=15, min_child_samples=200,
              random_state=SEED, verbose=-1)


def _cv_auc(X, y, folds, params=_SMALL):
    """Out-of-fold AUC of a small LightGBM."""
    oof = np.zeros(len(y))
    for tr, va in folds:
        model = lgb.LGBMClassifier(**params).fit(X.iloc[tr], y.iloc[tr])
        oof[va] = model.predict_proba(X.iloc[va])[:, 1]
    return roc_auc_score(y, oof), oof


def univariate_auc(X, y, folds=None):
    """5-fold CV AUC of a model that sees one feature at a time. A leaked feature would stand out.
    One single-threaded model per feature, features run in parallel (much faster than threading tiny models)."""
    folds = folds or make_folds(y)
    params = {**_SMALL, "n_jobs": 1}
    aucs = Parallel(n_jobs=-1)(delayed(_cv_auc)(X[[col]], y, folds, params) for col in X.columns)
    rows = [{"feature": col, "auc": auc} for col, (auc, _) in zip(X.columns, aucs)]
    return pd.DataFrame(rows).sort_values("auc", ascending=False).reset_index(drop=True)


# Columns describing events that already happened, so they must be <= 0 (days/months before the application).
# Scheduled dates (e.g. bureau DAYS_CREDIT_ENDDATE) may be positive and are left out.
PAST_EVENT_COLUMNS = {
    "bureau": ["DAYS_CREDIT", "DAYS_ENDDATE_FACT", "DAYS_CREDIT_UPDATE"],
    "bureau_balance": ["MONTHS_BALANCE"],
    "POS_CASH_balance": ["MONTHS_BALANCE"],
    "credit_card_balance": ["MONTHS_BALANCE"],
    "previous_application": ["DAYS_DECISION", "DAYS_FIRST_DRAWING", "DAYS_FIRST_DUE", "DAYS_LAST_DUE",
                             "DAYS_TERMINATION"],
    "installments_payments": ["DAYS_INSTALMENT", "DAYS_ENTRY_PAYMENT"],
}


def future_value_check():
    """Share of rows in each past-event column that point after the application date."""
    rows = []
    for table, cols in PAST_EVENT_COLUMNS.items():
        df = pd.read_csv(RAW / f"{table}.csv", usecols=cols)
        for col in cols:
            s = df[col].dropna()
            placeholder = s == DAYS_PLACEHOLDER
            real = s[~placeholder]
            rows.append({"table": table, "column": col, "rows": len(s), "future_rows": int((real > 0).sum()),
                         "max_value": real.max(), "placeholder_365243_pct": 100 * placeholder.mean()})
    return pd.DataFrame(rows)


def adversarial_validation(dev_X, test_X):
    """Train a model to tell dev rows from test rows. AUC near 0.5 = same distribution, so CV should
    transfer to the test set. Returns (auc, feature importance)."""
    X = pd.concat([dev_X, test_X], ignore_index=True)
    y = pd.Series(np.r_[np.zeros(len(dev_X)), np.ones(len(test_X))])
    auc, _ = _cv_auc(X, y, make_folds(y))
    model = lgb.LGBMClassifier(**_SMALL).fit(X, y)
    imp = pd.Series(model.booster_.feature_importance("gain"), index=X.columns).sort_values(ascending=False)
    return auc, imp / imp.sum()
