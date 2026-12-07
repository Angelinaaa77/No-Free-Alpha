"""Holdout split tests: the holdout must never leak into training data."""

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data import ID, TARGET, make_holdout, split_dev_holdout  # noqa: E402


@pytest.fixture
def fake_train():
    rng = np.random.default_rng(0)
    n = 10_000
    return pd.DataFrame({ID: np.arange(100_000, 100_000 + n), TARGET: (rng.random(n) < 0.08).astype(int)})


def test_holdout_is_disjoint_and_complete(fake_train, tmp_path):
    ids = make_holdout(fake_train, path=tmp_path / "ids.csv")
    dev, hold = split_dev_holdout(fake_train, ids)
    assert set(dev[ID]).isdisjoint(hold[ID])
    assert len(dev) + len(hold) == len(fake_train)
    assert len(hold) == pytest.approx(0.2 * len(fake_train), abs=1)


def test_holdout_is_stratified(fake_train, tmp_path):
    ids = make_holdout(fake_train, path=tmp_path / "ids.csv")
    dev, hold = split_dev_holdout(fake_train, ids)
    assert hold[TARGET].mean() == pytest.approx(fake_train[TARGET].mean(), abs=0.002)
    assert dev[TARGET].mean() == pytest.approx(fake_train[TARGET].mean(), abs=0.002)


def test_holdout_is_frozen(fake_train, tmp_path):
    """Second call reads the saved IDs instead of re-splitting."""
    path = tmp_path / "ids.csv"
    first = make_holdout(fake_train, path=path)
    shuffled = fake_train.sample(frac=1, random_state=1)
    second = make_holdout(shuffled, path=path)
    assert first.equals(second)


def test_real_holdout_file_matches_data():
    """If the real split exists, it must be 20% of application_train with no duplicates."""
    from data import HOLDOUT_IDS, RAW

    if not HOLDOUT_IDS.exists() or not (RAW / "application_train.csv").exists():
        pytest.skip("real data not available")
    ids = pd.read_csv(HOLDOUT_IDS)[ID]
    train_ids = pd.read_csv(RAW / "application_train.csv", usecols=[ID])[ID]
    assert ids.is_unique
    assert ids.isin(train_ids).all()
    assert len(ids) == math.ceil(0.2 * len(train_ids))  # sklearn rounds test size up
