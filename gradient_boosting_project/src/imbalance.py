"""Does re-weighting the rare class help? Run once from the project root:

    python src/imbalance.py

Same fixed LightGBM and the same 5 folds as the feature-engineering stage; only scale_pos_weight changes.
Each default is weighted 1x, sqrt(neg/pos) ~ 3.4x or neg/pos ~ 11.4x (the "balanced" setting).
Reports ranking quality (AUC, average precision) and probability quality (log loss, Brier score,
mean predicted vs actual default rate). Writes outputs/class_weight_check.csv and
outputs/imbalance_calibration.png."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss

import models
import plots
from data import OUTPUTS, make_folds
from tune import load_dev_matrix


def main():
    X, y = load_dev_matrix()
    folds = make_folds(y)
    ratio = (y == 0).sum() / (y == 1).sum()
    weights = {"no weighting (1x)": 1.0, f"sqrt weighting ({np.sqrt(ratio):.1f}x)": np.sqrt(ratio),
               f"balanced ({ratio:.1f}x)": ratio}
    rows, oofs = [], {}
    for name, w in weights.items():
        model = models.lightgbm_fixed().set_params(scale_pos_weight=w)
        r = models.run_cv(name, model, X, y, folds)
        p = r["oof"]
        oofs[name] = p
        rows.append({"weighting": name, "scale_pos_weight": w, "cv_auc_mean": r["cv_auc_mean"],
                     "cv_auc_std": r["cv_auc_std"], "average_precision": average_precision_score(y, p),
                     "log_loss": log_loss(y, p), "brier": brier_score_loss(y, p),
                     "mean_predicted": p.mean(), "actual_default_rate": y.mean(),
                     **{f"fold_{i + 1}": a for i, a in enumerate(r["fold_aucs"])}})
    table = pd.DataFrame(rows)
    table.to_csv(OUTPUTS / "class_weight_check.csv", index=False)
    plots.set_style()
    plots.plot_calibration(y, oofs)
    print(table.drop(columns=[f"fold_{i}" for i in range(1, 6)]).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
