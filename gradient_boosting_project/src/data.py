"""Load the Home Credit tables and create the locked holdout split."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

SEED = 42
HOLDOUT_SIZE = 0.20
N_FOLDS = 5
ID, TARGET = "SK_ID_CURR", "TARGET"

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"
HOLDOUT_IDS = ROOT / "data" / "holdout_ids.csv"


def downcast(df):
    """Shrink numeric dtypes: float64 -> float32, int64 -> smallest int. Roughly halves memory."""
    dtypes = {col: "float32" for col in df.select_dtypes("float64").columns}
    for col in df.select_dtypes("int64").columns:
        dtypes[col] = pd.to_numeric(df[col], downcast="integer").dtype
    return df.astype(dtypes).copy()  # copy() merges the per-column blocks astype leaves behind


def load_table(name, **kwargs):
    """Read one raw csv (e.g. 'bureau') with downcast dtypes."""
    return downcast(pd.read_csv(RAW / f"{name}.csv", **kwargs))


def make_holdout(train, path=HOLDOUT_IDS):
    """Stratified 20% holdout. IDs are saved once and reused, so the split never moves."""
    if path.exists():
        return pd.read_csv(path)[ID]
    _, hold = train_test_split(
        train[[ID, TARGET]], test_size=HOLDOUT_SIZE, stratify=train[TARGET], random_state=SEED
    )
    ids = hold[ID].sort_values().reset_index(drop=True)
    ids.to_frame().to_csv(path, index=False)
    return ids


def split_dev_holdout(train, holdout_ids):
    """Return (dev, holdout). Dev is the only data used for CV, features and tuning."""
    mask = train[ID].isin(holdout_ids)
    return train[~mask].reset_index(drop=True), train[mask].reset_index(drop=True)


def make_folds(y):
    """The one fixed set of 5 stratified folds used by every model and check in the project."""
    return list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y))


def load_application():
    """application_train split into dev / holdout, plus application_test."""
    train = load_table("application_train")
    test = load_table("application_test")
    dev, holdout = split_dev_holdout(train, make_holdout(train))
    print(f"dev {len(dev):,} | holdout {len(holdout):,} | test {len(test):,}")
    print(f"default rate  dev {dev[TARGET].mean():.4f} | holdout {holdout[TARGET].mean():.4f}")
    return dev, holdout, test
