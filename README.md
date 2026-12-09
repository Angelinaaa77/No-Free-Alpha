# StockMarket Projects

Five quant projects on asset pricing, volatility, stat arb and machine learning.
Each one asks a clear question, tests it out of sample, and reports what failed as well as what worked.

## Projects

| # | Project | Question | Methods | Headline result |
|---|---|---|---|---|
| 1 | [CAPM](capm_project/) | How much of a stock's return does the market explain? | OLS, rolling beta, residual diagnostics, SML | Betas **0.49 (JNJ) to 1.20 (AAPL)**; growth stocks keep significant alpha |
| 2 | [GARCH](garch_project/) | How should we model and forecast index volatility? | GARCH, Student-t, GJR-skewt, walk-forward 99% VaR | GJR-skewt passes **8 of 8** VaR backtests; normal GARCH fails 4 |
| 3 | [Pairs trading](pairs_trading_project/) | Does cointegration pairs trading still make money? | Engle-Granger, z-score signals, walk-forward backtest, costs | Out-of-sample net Sharpe **-0.47**; most "cointegrated" pairs are false positives |
| 4 | [Gradient boosting](gradient_boosting_project/) | Who will default on a loan? | LightGBM, XGBoost, CatBoost, Optuna, SHAP | Holdout AUC **0.7976**, Kaggle private **0.7945**; features beat algorithms |
| 5 | [Fama-French](fama_french_project/) | Which factors explain returns, and can new ones beat them? | FF3/FF5/Carhart, GRS, point-in-time S&P 500 backtests | FF3 lifts R² **0.73 → 0.91**; best new factor's Sharpe drops **0.93 → 0.13** out of sample |

## Key takeaways

- **CAPM:** gets the direction right but breaks on alpha, time-varying beta and fat tails.
- **GARCH:** high volatility ≠ persistent volatility; only bad news raises variance in 3 of 4 markets.
- **Pairs trading:** a tiny in-sample edge (Sharpe 0.08) disappears out of sample; all 27 threshold settings lose.
- **Gradient boosting:** engineered features add **+0.033 AUC**, more than **2x** the gain from boosted trees, tuning and blending combined (+0.014).
- **Fama-French:** survivorship bias alone inflates returns from **13.6%** to **17.5%/yr**.

## How they connect

- **CAPM → Fama-French:** one factor, then 3 to 5, then new factors built from SEC filings.
- **CAPM → GARCH:** CAPM residuals show volatility clustering; GARCH models it directly.
- **Pairs trading and Fama-French:** both are long-short S&P 500 backtests with costs and a frozen out-of-sample period.
- **Gradient boosting:** the same validation discipline (locked holdout, leakage checks) on a credit-risk problem.

## Shared practices

- **Out-of-sample first:** parameters are chosen on an early period or CV, then tested once on untouched data.
- **Bias checks:** look-ahead, survivorship, leakage and multiple testing are tested, not assumed away.
- **Costs included:** every trading backtest reports gross and net results, with a cost sensitivity.
- **Reproducible:** cached data in git, pinned `requirements.txt`, pytest suites for projects 3-5.

## Repository layout

Every project has the same structure:

```
<project>/
├── data/          cached inputs (large raw files are not in git)
├── src/           reusable Python modules
├── notebooks/     main walkthrough, calls src/
├── tests/         pytest checks (projects 3-5)
├── outputs/       figures and result tables
├── reports/       full write-up
├── README.md      summary and how to run it
└── requirements.txt
```

## Reports

| Project | Report | Notebook |
|---|---|---|
| CAPM | [CAPM_Report.md](capm_project/reports/CAPM_Report.md) | [capm_analysis.ipynb](capm_project/notebooks/capm_analysis.ipynb) |
| GARCH | [GARCH_report.md](garch_project/reports/GARCH_report.md) | [garch_analysis.ipynb](garch_project/notebooks/garch_analysis.ipynb) |
| Pairs trading | [Pairs_Trading_Report.md](pairs_trading_project/reports/Pairs_Trading_Report.md) | [pairs_trading_analysis.ipynb](pairs_trading_project/notebooks/pairs_trading_analysis.ipynb) |
| Gradient boosting | [final_report.md](gradient_boosting_project/reports/final_report.md) | [home_credit_analysis.ipynb](gradient_boosting_project/notebooks/home_credit_analysis.ipynb) |
| Fama-French | [final_report.md](fama_french_project/reports/final_report.md) | [fama_french_analysis.ipynb](fama_french_project/notebooks/fama_french_analysis.ipynb) |

## Getting started

Each project has its own environment:

```bash
cd capm_project            # or any other project
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

- Then follow the "Reproduce" / "Running it" section of that project's README.
- Gradient boosting needs the Kaggle data download (a Kaggle account and API key).
- Fama-French needs your own `User-Agent` in `src/sec.py` before downloading SEC filings.

## Tools

Python · pandas · NumPy · statsmodels · SciPy · arch · scikit-learn · LightGBM · XGBoost · CatBoost · Optuna · SHAP · matplotlib · pytest

Data: Yahoo Finance, FRED, Ken French Data Library, SEC EDGAR, Kaggle.
