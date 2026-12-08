# Gradient Boosting: Home Credit Default Risk

Predict which loan applicants will default, optimizing **ROC AUC**, on the Kaggle [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk) data.

- **Data:** 307,511 labelled applications plus 6 related tables (credit bureau, previous loans, installments, cards, POS)
- **Target:** binary, **8.07%** default rate
- **Models:** logistic regression, random forest, LightGBM, XGBoost, CatBoost

## Results

| Model | CV AUC | Holdout AUC | Kaggle public | Kaggle private |
|---|---|---|---|---|
| Logistic regression | 0.7800 | 0.7832 | 0.7864 | 0.7785 |
| LightGBM, Optuna-tuned | 0.7930 | 0.7967 | 0.7945 | 0.7937 |
| **Blend** (LightGBM + XGBoost + CatBoost) | **0.7937** | **0.7976** | **0.7947** | **0.7945** |

- **CV, a one-time 20% holdout and Kaggle's shifted test set agree within 0.006**, with the same model ranking.
- **Features beat algorithms.** Starting from an application-only logistic regression at 0.747:
  - engineered features +0.033 (secondary tables +0.025);
  - boosted trees +0.009;
  - tuning +0.004;
  - blending +0.001.
- Full write-up with the gradient boosting and regularization theory, and answers to the guide's seven questions: [reports/final_report.md](reports/final_report.md).

## EDA highlights (dev set)

- **8.1%** default rate: accuracy is meaningless, so we rank by AUC.
- **67 of 120** columns have missing values; missingness itself predicts default (housing data missing: **8.6%** vs **7.0%**).
- Strongest single signals are the external credit scores: lowest `EXT_SOURCE_3` quintile defaults **~5x** more than the highest.
- No feature correlates with the target beyond **|0.17|**: the signal is spread out, which suits boosted trees.
- `DAYS_EMPLOYED = 365243` is a placeholder for **18%** of applicants (pensioners), fixed in preprocessing.

## Baselines (5-fold CV AUC, application table only)

| Model | CV AUC |
|---|---|
| EXT_SOURCE mean rule (no training) | 0.7164 ± 0.0023 |
| Logistic regression | 0.7473 ± 0.0013 |
| LightGBM, default parameters | **0.7547 ± 0.0014** |

- LightGBM beats logistic regression in **all 5 folds**, with no tuning or feature engineering yet.

## Feature engineering (5-fold CV AUC, fixed untuned LightGBM)

| Features | Count | CV AUC | Gain |
|---|---|---|---|
| application table | 121 | 0.7567 | |
| + ratio features | 138 | 0.7639 | +0.0071 |
| + bureau (with bureau_balance) | 227 | 0.7741 | +0.0103 |
| + previous_application | 411 | 0.7802 | +0.0061 |
| + installments_payments | 441 | 0.7866 | +0.0063 |
| + POS_CASH_balance | 468 | 0.7876 | +0.0010 |
| + credit_card_balance | 500 | **0.7893 ± 0.0007** | +0.0017 |

- Feature engineering adds **+0.033 AUC**: **+0.025** from the secondary tables and +0.007 from the ratios. Every block improves all 5 folds.
- That is over 4x the gain from switching logistic regression to LightGBM (+0.007).
- Repayment history (`bureau`, installments, earlier applications) beats anything stated on the application.
- `CREDIT_TERM` (credit / annuity) scores **0.669** alone, vs 0.59 for the loan amount.
- The two shifted bureau-enquiry columns add nothing in CV (+0.0001 when dropped), so they are removed: **498 final features**.

## Model comparison (498 features, 5-fold CV AUC)

| Model | CV AUC | 5-fold CV time |
|---|---|---|
| Random forest | 0.7684 ± 0.0022 | 12 min |
| Logistic regression | 0.7800 ± 0.0018 | 4 min |
| CatBoost (500 trees) | 0.7874 ± 0.0013 | 10 min |
| LightGBM (500 trees) | 0.7894 ± 0.0014 | 4 min |
| XGBoost (500 trees) | 0.7902 ± 0.0013 | 4 min |
| CatBoost, early stopping | 0.7906 ± 0.0008 | 30 min |
| **LightGBM, Optuna-tuned** | **0.7930 ± 0.0012** | 13 min |
| Blend: tuned LightGBM + XGBoost + CatBoost | **0.7937 ± 0.0009** | 49 min |

- With the same budget the three boosting libraries are within **0.003** of each other. LightGBM beats logistic regression by **+0.009** in all 5 folds.
- Optuna (23 trials) prefers **small, heavily regularized trees** (8 leaves, 700+ rows per leaf): **+0.0036** over fixed parameters.
- Early stopping uses 10% of each training fold, never the validation fold, so CV scores stay honest.
- The blend adds only +0.0007: the models rank applicants almost alike (Spearman 0.95-0.97).

## Holdout results (61,503 unseen applicants, used once)

| Model | CV AUC | Holdout AUC | 95% bootstrap CI |
|---|---|---|---|
| Logistic regression | 0.7800 | 0.7832 | 0.776-0.790 |
| XGBoost | 0.7891 | 0.7925 | 0.786-0.799 |
| CatBoost | 0.7906 | 0.7965 | 0.790-0.803 |
| **LightGBM, tuned** | 0.7930 | **0.7967** | 0.790-0.803 |
| **Blend** | 0.7937 | **0.7976** | 0.791-0.804 |

- **CV held up out of sample:** every model gains +0.003 to +0.006 on the holdout (refit on all dev rows), inside the bootstrap interval.
- LightGBM beats logistic regression by **+0.0135**; average precision is **0.303** vs 0.278 (random: 0.081).

## Threshold, drivers and errors (holdout, tuned LightGBM)

- **Cut-off:** 0.5 catches only 6% of defaults because just 8% of applicants default.
  - The best-F1 cut-off (**0.171**, set on dev OOF) flags 12% of applicants and catches **45% of defaults** at 29% precision (3.7x the base rate).
  - The right cut-off depends on the cost of a missed default vs a declined good customer.
- **Class weighting:** up-weighting defaults (3.4x or 11.4x) moves CV AUC by only ±0.0007 but inflates predicted default rates 2-4x.
  - The unweighted model stays close to calibrated (7.9% predicted vs 8.1% actual), so imbalance is handled by the cut-off instead.
- **Drivers (SHAP):** external credit scores lead by far. Next come loan term, annuity, bureau debt ratio and remaining POS instalments.
  - Engineered ratios hold **36%** of total gain; secondary tables **42%**.
- **Fairness flag:** `CODE_GENDER` ranks 3rd by SHAP. A production credit model would drop protected attributes and test for proxies.
- **Stability:** fold std **0.0012**; the same fold is hardest for 9 of 10 models, so the spread comes from the data, not the model.
- **Missed defaults look safe:** external score 0.48 vs 0.30 for caught defaults, older, longer employed, fewer late payments; pensioners are over-represented.
  - The remaining errors need new information, not a better algorithm.

## Kaggle submission

- `src/submit.py` writes `outputs/submission.csv` (the blend) from the test predictions saved in notebook Section 9.1.
- **The shift costs little:** dev and test are separable with AUC 0.86, yet the blend loses only 0.003 from holdout to the private leaderboard.
- Logistic regression loses more (-0.005), so the LightGBM gap widens to **+0.015** on the private leaderboard.

## Leakage and shift checks

- **No leakage found.** Best single-feature CV AUC is **0.66** (`EXT_SOURCE_3`); the ID column scores **0.50**.
- Secondary tables: only **17 of 1.7M** bureau rows are dated after the application (clipped to 0).
- **Test set is a different population:** a dev-vs-test classifier reaches **AUC 0.86**. Revolving loans drop from **9.5%** to **0.9%**, and loans are shorter.
  - Holdout AUC measures same-population performance; the Kaggle score measures performance after the shift.

## Validation design

- **20% stratified holdout**, split once and saved to `data/holdout_ids.csv`. Used only once, at the end.
- **5-fold stratified CV** on the other 80%. All feature and tuning choices use CV AUC only.
- **Kaggle late submission** score as a second out-of-sample check.

## Stages

1. Setup: environment, data download, holdout split
2. EDA: target balance, missing values, distributions, correlations
3. Preprocessing and leakage check
4. Baseline: logistic regression and default LightGBM
5. Feature engineering: application ratios, then the 6 secondary tables one at a time
6. Model comparison and Optuna tuning
7. Evaluation: holdout AUC, ROC/PR, threshold, SHAP, error analysis
8. Kaggle submission and final report

## Structure

    gradient_boosting_project/
    ├── data/
    │   ├── raw/              Kaggle csv files (not in git)
    │   ├── processed/        cached feature tables (not in git)
    │   └── holdout_ids.csv   locked holdout split
    ├── notebooks/            home_credit_analysis.ipynb
    ├── src/
    │   ├── data.py           load tables, downcast dtypes, holdout split
    │   ├── eda.py            variable types, missing summary, anomalies
    │   ├── preprocess.py     anomaly fixes, category encoding, logistic regression pipeline
    │   ├── leakage.py        single-feature AUC, future-date check, adversarial validation
    │   ├── features.py       application ratios, secondary-table aggregates, cached joins
    │   ├── models.py         shared CV routine, all models, early stopping, rank blend
    │   ├── tune.py           Optuna search for LightGBM (run once, results in outputs/)
    │   ├── imbalance.py      class-weight experiment: AUC and calibration (run once)
    │   ├── evaluate.py       holdout AUC with bootstrap CI, thresholds, error profile, importance by table
    │   ├── submit.py         Kaggle submission files from saved test predictions
    │   └── plots.py          all figures
    ├── tests/                holdout split, preprocessing, CV, feature and evaluation checks
    ├── outputs/              figures and result tables
    ├── reports/              final_report.md
    └── requirements.txt

## Running it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # macOS: brew install libomp first

# Data: accept the competition rules on Kaggle, put your API key in ~/.kaggle/kaggle.json
kaggle competitions download -c home-credit-default-risk -p data/raw
unzip data/raw/home-credit-default-risk.zip -d data/raw

pytest tests
python src/tune.py --trials 60 --timeout 6000   # optional: redo the Optuna search (~1.5 h on CPU)
python src/imbalance.py                          # optional: class-weight experiment (~12 min)
(cd notebooks && jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=10800 home_credit_analysis.ipynb)   # ~3 h on CPU, no GPU needed
python src/submit.py
kaggle competitions submit -c home-credit-default-risk -f outputs/submission.csv -m "blend"
```
