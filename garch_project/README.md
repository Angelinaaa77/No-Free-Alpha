# GARCH Models for Global Equity Indices

Volatility models for four equity indices, tested with out-of-sample 99% VaR backtests.

- **Indices:** S&P 500 (`^GSPC`), EURO STOXX 50 (`^STOXX50E`), Nikkei 225 (`^N225`), FTSE 100 (`^FTSE`)
- **Period:** April 2007 to September 2026 (~4,800 observations per index)

## Key findings

**High volatility does not mean persistent volatility.**
- Nikkei: most volatile (**23.9%** annualised) but shortest memory (half-life **18 days**).
- SPX: less volatile (**19.8%**) but most persistent (half-life **44 days**).

**Good news does not move variance.**
- In 3 of 4 markets the fitted ARCH coefficient is **zero**: only negative shocks raise variance.
- Only the Nikkei reacts to positive shocks, and its negative-to-positive response ratio is still **6:1**.

**Persistence differences are not statistically significant.**
- SPX vs Nikkei: **t = 0.91**.
- The ranking holds across model specifications but not across sample periods: FTSE drops from **second to last** after a 2016 split.

**Model choice changes the risk numbers.** Out-of-sample 99% VaR:

| Specification | Violation rate | Backtests failed |
|---|---|---|
| Normal GARCH | 2.02% | 4 of 8 |
| t-GARCH | 1.31% | 3 of 8 |
| GJR-skewt | 1.17% | 0 of 8 |

- Normal shocks breach at **twice** the nominal rate: red zone under a Basel traffic-light framework.

## Method

Seven stages. Each one diagnoses a failure before fixing it.

1. **Data:** log returns and summary statistics. No calendar alignment across markets.
2. **Specification tests:** ARCH-LM rejects constant variance in **all 16 tests**; Ljung-Box on squared returns is **40 to 80x** larger than on returns.
3. **GARCH(1,1):** persistence, half-life, standard errors.
4. **Student-t:** standardised residuals under normality still have excess kurtosis of **1.4 to 2.0**.
5. **GJR-skewt:** residual skewness of **−0.37 to −0.62** is untouched by symmetric models.
6. **Cross-market comparison:** sub-sample robustness and news impact curves.
7. **VaR backtesting:** Kupiec and Christoffersen tests, walk-forward from 2016.

## Structure

    garch_project/
    ├── data/               cached return series
    ├── notebooks/          garch_analysis.ipynb
    ├── src/
    │   ├── data_loader.py      download, log returns, summary stats
    │   ├── diagnostics.py      ARCH-LM, Ljung-Box
    │   ├── garch_models.py     estimation, persistence, half-life
    │   ├── var_backtest.py     walk-forward VaR, Kupiec, Christoffersen
    │   └── plots.py            all figures
    ├── outputs/            figures and result tables
    ├── reports/            written report
    └── requirements.txt

## Running it

    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    jupyter lab notebooks/garch_analysis.ipynb

- The notebook runs top to bottom.
- Data is cached in `data/index_returns.csv`. Yahoo Finance revises history, so this snapshot is what reproduces the reported figures exactly.

## Limitations

- **GARCH ignores what caused a shock.** The Nikkei's −12% yen carry unwind (August 2024) and similar moves in the 2008 credit crisis enter the model the same way.
- **Parameters are fixed across nineteen years.** The sub-sample results reject this.
- **Persistence differences across markets are not statistically significant.**
