# Gradient Boosting: Home Credit Default Risk

Predict which loan applicants will default, optimizing **ROC AUC**, on the Kaggle [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk) data.

- **Data:** 307,511 labelled applications plus 6 related tables (credit bureau, previous loans, installments, cards, POS)
- **Target:** binary, **8.07%** default rate
- **Models:** logistic regression, random forest, LightGBM, XGBoost, CatBoost

> Status: in progress (Stage 4 of 8 done). Results will be added as each stage is finished.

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
    │   ├── models.py         shared CV routine, baseline models
    │   └── plots.py          all figures
    ├── tests/                holdout split, preprocessing and CV checks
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
