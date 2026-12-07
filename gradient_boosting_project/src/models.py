"""One CV routine for every model, so all comparisons use the same folds and the same metric."""

import time

import catboost as cb
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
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


# Same tree budget for every boosting library in the comparison: 500 trees, learning rate 0.05, depth ~6
def random_forest():
    """Bagged deep trees: the classic non-boosted ensemble. Leaves of >= 50 rows keep probabilities smooth."""
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=50, max_features="sqrt",
                                  n_jobs=-1, random_state=SEED)


def xgboost_fixed(**params):
    return xgb.XGBClassifier(**{"n_estimators": 500, "learning_rate": 0.05, "max_depth": 6,
                                "colsample_bytree": 0.5, "tree_method": "hist", "enable_categorical": True,
                                "random_state": SEED, **params})


def catboost_fixed(cat_cols, **params):
    return cb.CatBoostClassifier(**{"iterations": 500, "learning_rate": 0.05, "depth": 6,
                                    "cat_features": cat_cols, "random_seed": SEED, "verbose": 0,
                                    "allow_writing_files": False, **params})


ES_FRACTION, ES_ROUNDS = 0.10, 200


def fit_early_stopping(model, X_fit, y_fit, X_es, y_es, rounds=ES_ROUNDS):
    """Fit with early stopping on a separate slice of the training fold.
    Returns (model, number of trees kept). Prediction then uses the best iteration."""
    if isinstance(model, lgb.LGBMClassifier):
        model.fit(X_fit, y_fit, eval_X=X_es, eval_y=y_es, eval_metric="auc",
                  callbacks=[lgb.early_stopping(rounds, verbose=False)])
        return model, model.best_iteration_
    if isinstance(model, xgb.XGBClassifier):
        model.set_params(early_stopping_rounds=rounds, eval_metric="auc")
        model.fit(X_fit, y_fit, eval_set=[(X_es, y_es)], verbose=False)
        return model, model.best_iteration + 1
    if isinstance(model, cb.CatBoostClassifier):
        model.set_params(early_stopping_rounds=rounds, eval_metric="AUC", use_best_model=True)
        model.fit(X_fit, y_fit, eval_set=(X_es, y_es))
        return model, model.get_best_iteration() + 1
    raise TypeError(f"no early stopping for {type(model).__name__}")


def es_split(tr, y):
    """Split training-fold indices into (fit, early-stopping) parts, stratified."""
    return train_test_split(tr, test_size=ES_FRACTION, stratify=y.iloc[tr], random_state=SEED)


def fresh_copy(model):
    """Unfitted copy of a model. sklearn's clone() rejects CatBoost (its cat_features parameter fails
    clone's identity check), so CatBoost is rebuilt from its parameters instead."""
    if isinstance(model, cb.CatBoostClassifier):
        return cb.CatBoostClassifier(**model.get_params())
    return clone(model)


def run_cv(name, model, X, y, folds=None, early_stopping=False):
    """Fit a fresh copy of `model` on each training fold and score the held-out fold.
    With early_stopping, 10% of the training fold picks the number of trees; the held-out fold is
    never used for any choice, so its score stays honest.
    Returns a dict with fold AUCs, overall out-of-fold (OOF) AUC, OOF predictions and fit time."""
    folds = folds or make_folds(y)
    oof = np.full(len(y), np.nan)
    fold_aucs, n_trees = [], []
    start = time.time()
    for tr, va in folds:
        if early_stopping:
            fit_idx, es_idx = es_split(tr, y)
            m, n = fit_early_stopping(fresh_copy(model), X.iloc[fit_idx], y.iloc[fit_idx], X.iloc[es_idx], y.iloc[es_idx])
            n_trees.append(n)
        else:
            m = fresh_copy(model).fit(X.iloc[tr], y.iloc[tr])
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
        "n_trees": n_trees,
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


def rank_blend(name, results, y, folds=None):
    """Equal-weight average of the models' OOF ranks, scored fold by fold.
    No weights are fitted, so the blend cannot overfit the validation folds."""
    folds = folds or make_folds(y)
    oof = np.full(len(y), np.nan)
    fold_aucs = []
    for _, va in folds:
        ranks = [pd.Series(r["oof"][va]).rank(pct=True).to_numpy() for r in results]
        oof[va] = np.mean(ranks, axis=0)
        fold_aucs.append(roc_auc_score(y.iloc[va], oof[va]))
    result = {"model": name, "cv_auc_mean": np.mean(fold_aucs), "cv_auc_std": np.std(fold_aucs),
              "oof_auc": roc_auc_score(y, oof), "fold_aucs": fold_aucs,
              "fit_seconds": sum(r["fit_seconds"] for r in results), "oof": oof, "n_trees": []}
    print(f"{name:28s} CV AUC {result['cv_auc_mean']:.4f} ± {result['cv_auc_std']:.4f}")
    return result
