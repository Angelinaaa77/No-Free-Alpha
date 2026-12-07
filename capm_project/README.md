# CAPM Analysis: 10 U.S. Stocks

Estimates market beta for 10 U.S. stocks from 10 different sectors with the Capital Asset Pricing Model,
then tests where CAPM works and where it breaks.

- **Stocks:** AAPL, JPM, AMZN, XOM, CAT, JNJ, PG, NEE, AMT, GOOG
- **Market:** S&P 500 · **Risk-free rate:** 3-month T-bill (FRED)
- **Period:** Jan 2015 to Dec 2025 (2,764 trading days)

## Key findings

- Betas range from **0.49 (JNJ)** to **1.20 (AAPL)**: defensive sectors below 1, growth and cyclical sectors above 1.
- **3 of 10** stocks (AAPL, AMZN, GOOG) have significant alpha, so CAPM misses something for growth stocks.
- Beta **changes over time** and spikes in crises, breaking CAPM's constant-beta assumption.
- Residuals have **fat tails** (kurtosis 6.8 to 19.0 vs 3 for a normal) and volatility clustering.
- The beta > 1 / beta < 1 split is the same with **daily or monthly** data.

![Beta comparison](outputs/beta_comparison.png)

## Project structure

```
data/        saved prices and risk-free rate (so results are reproducible)
src/         data_loader.py, regression.py, plots.py
notebooks/   capm_analysis.ipynb (main walkthrough, calls src/)
outputs/     charts and result tables
reports/     CAPM_Report.md
```

## Reproduce

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Open `notebooks/capm_analysis.ipynb` with the `.venv` kernel and run all cells.
It uses the saved data by default; set `DOWNLOAD = True` to pull fresh data.
