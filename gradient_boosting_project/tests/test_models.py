"""CV routine tests: every row scored exactly once, by a model that never saw it."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data import make_folds  # noqa: E402
from models import run_cv  # noqa: E402


class Memorizer(BaseEstimator, ClassifierMixin):
    """Predicts the true label for rows it trained on, 0.5 otherwise. Perfect AUC would mean leakage."""

    def fit(self, X, y):
        self.seen_ = dict(zip(X["key"], y))
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        p = np.array([self.seen_.get(k, 0.5) for k in X["key"]], dtype=float)
        return np.c_[1 - p, p]


def test_oof_covers_every_row_once():
    y = pd.Series(np.r_[np.zeros(80), np.ones(20)].astype(int))
    folds = make_folds(y)
    va = np.concatenate([v for _, v in folds])
    assert sorted(va) == list(range(len(y)))


def test_validation_rows_are_never_trained_on():
    rng = np.random.default_rng(0)
    y = pd.Series((rng.random(500) < 0.2).astype(int))
    X = pd.DataFrame({"key": np.arange(500)})
    res = run_cv("memorizer", Memorizer(), X, y)
    assert not np.isnan(res["oof"]).any()
    assert res["oof_auc"] == 0.5  # every validation row is unseen -> constant 0.5


def test_early_stopping_cv_scores_every_row():
    import lightgbm as lgb
    from models import ES_FRACTION
    rng = np.random.default_rng(1)
    X = pd.DataFrame({"a": rng.normal(size=600), "b": rng.normal(size=600)})
    y = pd.Series((X.a + rng.normal(size=600) > 1).astype(int))
    res = run_cv("es", lgb.LGBMClassifier(n_estimators=300, verbose=-1), X, y, early_stopping=True)
    assert not np.isnan(res["oof"]).any() and len(res["n_trees"]) == 5
    assert all(1 <= n <= 300 for n in res["n_trees"]) and 0 < ES_FRACTION < 0.5
    assert res["oof_auc"] > 0.7  # signal in `a` is found


def test_catboost_runs_in_cv_with_categories():
    from models import catboost_fixed
    rng = np.random.default_rng(2)
    X = pd.DataFrame({"a": rng.normal(size=300), "c": rng.choice(["x", "y", "missing"], size=300)})
    y = pd.Series((X.a > 0.5).astype(int))
    for es in (False, True):
        res = run_cv("cb", catboost_fixed(["c"], iterations=50), X, y, early_stopping=es)
        assert not np.isnan(res["oof"]).any()
