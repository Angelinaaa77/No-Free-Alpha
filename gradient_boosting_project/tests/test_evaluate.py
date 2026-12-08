"""Evaluation helpers on tiny known cases."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from evaluate import block_of, bootstrap_auc, outcome_groups, threshold_metrics  # noqa: E402

Y = np.array([1, 1, 0, 0, 0])
P = np.array([0.9, 0.2, 0.6, 0.1, 0.05])


def test_threshold_metrics_counts():
    m = threshold_metrics(Y, P, 0.5)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (1, 1, 1, 2)
    assert m["precision"] == 0.5 and m["recall"] == 0.5 and m["flagged_share"] == 0.4


def test_outcome_groups_match_counts():
    assert outcome_groups(Y, P, 0.5).tolist() == ["TP", "FN", "FP", "TN", "TN"]


def test_bootstrap_interval_brackets_auc():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    p = y * 0.3 + rng.random(2000)
    lo, hi = bootstrap_auc(y, p, n=200)
    from sklearn.metrics import roc_auc_score
    assert lo < roc_auc_score(y, p) < hi and hi - lo < 0.1


def test_block_of():
    app = {"AMT_CREDIT"}
    assert block_of("BUR_DAYS_CREDIT_MIN", app) == "bureau"
    assert block_of("AMT_CREDIT", app) == "application"
    assert block_of("CREDIT_TERM", app) == "ratio features"
