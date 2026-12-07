"""Optuna search for LightGBM on the final feature set. Run once from the project root:

    python src/tune.py --trials 60 --timeout 6000

Each trial = 5-fold CV on the dev set, with the tree count picked by early stopping on 10% of each
training fold (never on the validation fold). Weak trials are pruned after a few folds.
The study is stored in data/processed/optuna_lightgbm.db, so a stopped run can be resumed.
Writes outputs/optuna_trials.csv and outputs/lightgbm_best_params.json."""

import argparse
import json

import lightgbm as lgb
import numpy as np
import optuna
from sklearn.metrics import roc_auc_score

import features
import models
from data import OUTPUTS, PROCESSED, SEED, TARGET, load_application, make_folds
from preprocess import clean_application, feature_columns, to_categorical

SEARCH_LR = 0.05  # moderate rate keeps each trial a few minutes; the final model uses a lower one
STUDY, DB = "lightgbm", PROCESSED / "optuna_lightgbm.db"
BEST_PARAMS = OUTPUTS / "lightgbm_best_params.json"


def search_space(trial):
    return {
        "num_leaves": trial.suggest_int("num_leaves", 8, 128, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 20, 1000, log=True),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.1, 0.8),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 100, log=True),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
        "min_split_gain": trial.suggest_float("min_split_gain", 0.0, 1.0),
    }


def make_objective(X, y, folds):
    def objective(trial):
        params = search_space(trial)
        aucs, n_trees = [], []
        for k, (tr, va) in enumerate(folds):
            fit_idx, es_idx = models.es_split(tr, y)
            model = lgb.LGBMClassifier(n_estimators=5000, learning_rate=SEARCH_LR, subsample_freq=1,
                                       random_state=SEED, verbose=-1, **params)
            model, n = models.fit_early_stopping(model, X.iloc[fit_idx], y.iloc[fit_idx],
                                                 X.iloc[es_idx], y.iloc[es_idx])
            aucs.append(roc_auc_score(y.iloc[va], model.predict_proba(X.iloc[va])[:, 1]))
            n_trees.append(n)
            trial.report(np.mean(aucs), k)  # same fold order in every trial, so steps are comparable
            if trial.should_prune():
                raise optuna.TrialPruned()
        trial.set_user_attr("fold_aucs", aucs)
        trial.set_user_attr("n_trees", n_trees)
        return float(np.mean(aucs))
    return objective


def load_dev_matrix():
    dev, _, _ = load_application()
    dev = clean_application(dev)
    X = features.build_matrix(dev)
    num, cat = feature_columns(X)
    return to_categorical(X[num + cat], X, cat), dev[TARGET]


def main(n_trials, timeout):
    X, y = load_dev_matrix()
    study = optuna.create_study(
        study_name=STUDY, storage=f"sqlite:///{DB}", load_if_exists=True, direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED, n_startup_trials=10),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=1),
    )
    done = len([t for t in study.trials if t.state.is_finished()])
    study.optimize(make_objective(X, y, make_folds(y)), n_trials=max(n_trials - done, 0), timeout=timeout)

    trials = study.trials_dataframe(attrs=("number", "value", "state", "duration", "params", "user_attrs"))
    trials.to_csv(OUTPUTS / "optuna_trials.csv", index=False)
    best = study.best_trial
    BEST_PARAMS.write_text(json.dumps({
        "cv_auc": best.value, "fold_aucs": best.user_attrs["fold_aucs"], "n_trees": best.user_attrs["n_trees"],
        "search_learning_rate": SEARCH_LR, "params": best.params,
    }, indent=2))
    print(f"best CV AUC {best.value:.4f} (trial {best.number}) {best.params}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=60)
    parser.add_argument("--timeout", type=int, default=6000, help="seconds")
    args = parser.parse_args()
    optuna.logging.set_verbosity(optuna.logging.INFO)  # one line per trial
    main(args.trials, args.timeout)
