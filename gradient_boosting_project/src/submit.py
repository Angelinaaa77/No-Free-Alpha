"""Write Kaggle submission files from the test predictions saved in notebook Section 9.1.

    python src/submit.py

- outputs/submission.csv: the blend, the main submission.
- data/processed/submission_<model>.csv: single models, submitted only for comparison."""

import pandas as pd

from data import OUTPUTS, PROCESSED, RAW

ID, TARGET = "SK_ID_CURR", "TARGET"
MAIN = "Blend"
COMPARE = ["LightGBM tuned", "Logistic regression"]


def make_submission(preds, model, ids):
    """One row per test applicant, in sample_submission order. AUC only needs a ranking, so the
    blend's rank average (0-1) is a valid score even though it is not a probability."""
    sub = ids.merge(preds[[ID, model]], on=ID, how="left").rename(columns={model: TARGET})
    assert len(sub) == len(ids) and sub[TARGET].notna().all() and sub[TARGET].between(0, 1).all()
    return sub


def main():
    preds = pd.read_parquet(PROCESSED / "test_predictions.parquet")
    ids = pd.read_csv(RAW / "sample_submission.csv", usecols=[ID])
    paths = {MAIN: OUTPUTS / "submission.csv"}
    paths.update({m: PROCESSED / f"submission_{m.lower().replace(' ', '_')}.csv" for m in COMPARE})
    for model, path in paths.items():
        make_submission(preds, model, ids).to_csv(path, index=False)
        print(f"{model:20s} -> {path}")


if __name__ == "__main__":
    main()
