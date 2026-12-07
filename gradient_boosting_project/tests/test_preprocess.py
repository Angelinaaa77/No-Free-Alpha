"""Preprocessing tests: cleaning keeps rows, encodings are learned from training data only."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from preprocess import QuantileClipper, clean_application, make_linear_preprocessor, to_categorical  # noqa: E402


@pytest.fixture
def raw():
    return pd.DataFrame({
        "SK_ID_CURR": [1, 2, 3, 4],
        "TARGET": [0, 1, 0, 0],
        "DAYS_EMPLOYED": [-100, 365243, -2000, 365243],
        "CODE_GENDER": ["F", "M", "XNA", "F"],
        "AMT_INCOME_TOTAL": [1e5, 2e5, np.nan, 1.17e8],
    })


def test_clean_application(raw):
    out = clean_application(raw)
    assert len(out) == len(raw)
    assert out["DAYS_EMPLOYED"].isna().sum() == 2
    assert out["DAYS_EMPLOYED_ANOM"].tolist() == [0, 1, 0, 1]
    assert "XNA" not in out["CODE_GENDER"].values
    assert (raw["DAYS_EMPLOYED"] == 365243).sum() == 2, "input must not be modified"


def test_unseen_category_becomes_nan():
    train = pd.DataFrame({"c": ["a", "b", "a"]})
    test = pd.DataFrame({"c": ["b", "z", None]})
    out = to_categorical(test, train, ["c"])
    assert list(out["c"].cat.categories) == ["a", "b"]
    assert out["c"].isna().tolist() == [False, True, True]


def test_clipper_uses_training_quantiles_only():
    clip = QuantileClipper(0.0, 0.5).fit(np.array([[0.0], [10.0], [20.0]]))
    assert clip.transform(np.array([[1000.0], [-5.0]])).ravel().tolist() == [10.0, 0.0]


def test_linear_preprocessor_handles_missing_and_unseen():
    train = pd.DataFrame({"x": [1.0, np.nan, 3.0, 4.0], "c": ["a", "b", None, "a"]})
    test = pd.DataFrame({"x": [np.nan, 1e9], "c": ["z", None]})
    pre = make_linear_preprocessor(["x"], ["c"]).fit(train)
    out = pre.transform(test)
    out = out.toarray() if hasattr(out, "toarray") else out
    assert np.isfinite(out).all()
    assert out.shape[0] == 2


def test_rf_and_catboost_inputs_keep_missing():
    from preprocess import to_codes, to_strings
    df = pd.DataFrame({"c": pd.Categorical(["x", None, "y"], categories=["x", "y"])})
    assert to_codes(df, ["c"]).c.isna().tolist() == [False, True, False]
    assert to_strings(df, ["c"]).c.tolist() == ["x", "missing", "y"]
