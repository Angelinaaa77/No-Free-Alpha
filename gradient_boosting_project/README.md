# Gradient Boosting: Home Credit Default Risk

Predict which loan applicants will default, optimizing **ROC AUC**, on the Kaggle [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk) data.

- **Data:** 307,511 labelled applications plus 6 related tables (credit bureau, previous loans, installments, cards, POS)
- **Target:** binary, **8.07%** default rate
- **Models:** logistic regression, random forest, LightGBM, XGBoost, CatBoost

> Status: in progress (Stage 5 of 8 done). Results will be added as each stage is finished.

## EDA highlights (dev set)

- **8.1%** default rate: accuracy is meaningless, so we rank by AUC.
- **67 of 120** columns have missing values; missingness itself predicts default (housing data missing: **8.6%** vs **7.0%**).
- Strongest single signals are the external credit scores: lowest `EXT_SOURCE_3` quintile defaults **~5x** more than the highest.
- No feature correlates with the target beyond **|0.17|**: the signal is spread out, which suits boosted trees.
- `DAYS_EMPLOYED = 365243` is a placeholder for **18%** of applicants (pensioners), fixed in preprocessing.

## Results so far (5-fold CV AUC, application table only)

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

- Secondary tables add **+0.033 AUC**, and every block improves all 5 folds. That is 4x the gain from switching logistic regression to LightGBM.
- Repayment history (`bureau`, installments, earlier applications) beats anything stated on the application.
- `CREDIT_TERM` (credit / annuity) scores **0.669** alone, vs 0.59 for the loan amount.
- The two shifted bureau-enquiry columns add nothing in CV (+0.0001 when dropped), so they are removed: **498 final features**.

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
    │   ├── models.py         shared CV routine, baselines, fixed LightGBM for feature tests
    │   └── plots.py          all figures
    ├── tests/                holdout split, preprocessing, CV and feature checks
    ├── outputs/              figures and result tables
    ├── reports/              written report
    └── requirements.txt

## Running it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # macOS: brew install libomp first

# Data: accept the competition rules on Kaggle, put your API key in ~/.kaggle/kaggle.json
kaggle competitions download -c home-credit-default-risk -p data/raw
unzip data/raw/home-credit-default-risk.zip -d data/raw

pytest tests
```
