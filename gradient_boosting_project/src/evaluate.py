"""Out-of-sample evaluation: AUC with bootstrap intervals, thresholds, error profiles, importance by block."""

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_auc_score

from data import SEED

BLOCKS = {"BUR_": "bureau", "PREV_": "previous_application", "INS_": "installments_payments",
          "POS_": "POS_CASH_balance", "CC_": "credit_card_balance"}


def bootstrap_auc(y, p, n=1000, seed=SEED):
    """95% interval for AUC by resampling rows. Shows how much a single holdout score can move."""
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        aucs.append(roc_auc_score(y[i], p[i]))
    return np.percentile(aucs, [2.5, 97.5])


def holdout_table(y, preds, cv_means):
    """Holdout AUC per model next to its CV AUC."""
    rows = []
    for name, p in preds.items():
        lo, hi = bootstrap_auc(y, p)
        auc = roc_auc_score(y, p)
        rows.append({"model": name, "cv_auc": cv_means.get(name, np.nan), "holdout_auc": auc,
                     "holdout_95ci_low": lo, "holdout_95ci_high": hi, "holdout_minus_cv": auc - cv_means.get(name, np.nan)})
    return pd.DataFrame(rows)


def best_f1_threshold(y, p):
    """Probability cut-off with the highest F1 (balance of precision and recall)."""
    precision, recall, thresholds = precision_recall_curve(y, p)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    return float(thresholds[np.argmax(f1[:-1])])


def threshold_metrics(y, p, threshold):
    """What happens when every applicant scored >= threshold is flagged (declined or reviewed)."""
    y, flag = np.asarray(y), np.asarray(p) >= threshold
    tn, fp, fn, tp = confusion_matrix(y, flag, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if tp + fp else np.nan
    recall = tp / (tp + fn)
    return {"threshold": threshold, "flagged_share": flag.mean(), "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if tp else 0.0,
            "false_positive_rate": fp / (fp + tn), "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def outcome_groups(y, p, threshold):
    """TP / FN / FP / TN label per applicant at a threshold."""
    y, flag = np.asarray(y).astype(bool), np.asarray(p) >= threshold
    return pd.Series(np.select([y & flag, y & ~flag, ~y & flag], ["TP", "FN", "FP"], "TN"))


def error_profile(X, groups, cols):
    """Median of selected features in each outcome group, plus group size."""
    prof = X[cols].assign(group=groups.to_numpy()).groupby("group").median().T
    prof = prof[["TP", "FN", "FP", "TN"]]
    prof.loc["applicants"] = groups.value_counts().reindex(prof.columns)
    return prof


def block_of(feature, application_cols):
    """Which source a feature comes from."""
    for prefix, block in BLOCKS.items():
        if feature.startswith(prefix):
            return block
    return "application" if feature in application_cols else "ratio features"


def importance_by_block(importance, application_cols):
    """Share of total gain contributed by each source table."""
    blocks = importance.index.map(lambda f: block_of(f, application_cols))
    share = importance.groupby(blocks).sum() / importance.sum()
    return share.sort_values(ascending=False)
