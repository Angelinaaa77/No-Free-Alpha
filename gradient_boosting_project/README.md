# Gradient Boosting: Home Credit Default Risk

Predict which loan applicants will default, optimizing **ROC AUC**, on the Kaggle [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk) data.

- **Data:** 307,511 labelled applications plus 6 related tables (credit bureau, previous loans, installments, cards, POS)
- **Target:** binary, **8.07%** default rate
- **Models:** logistic regression, random forest, LightGBM, XGBoost, CatBoost

> Status: in progress (Stage 2 of 8 done). Results will be added as each stage is finished.

## EDA highlights (dev set)

- **8.1%** default rate: accuracy is meaningless, so we rank by AUC.
- **67 of 120** columns have missing values; missingness itself predicts default (housing data missing: **8.6%** vs **7.0%**).
- Strongest single signals are the external credit scores: lowest `EXT_SOURCE_3` quintile defaults **~5x** more than the highest.
- No feature correlates with the target beyond **|0.17|**: the signal is spread out, which suits boosted trees.
- `DAYS_EMPLOYED = 365243` is a placeholder for **18%** of applicants (pensioners), fixed in preprocessing.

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
    │   └── plots.py          all figures
    ├── tests/                holdout leakage checks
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
