# Pairs Trading with Cointegration on S&P 500 Stocks

A walk-forward pairs trading backtest on S&P 500 stocks, 2002-2025.
Tuned on **2002-2014**, then tested untouched on **2015-2025**.

## Result

- **In-sample:** net Sharpe **0.08**, a tiny edge.
- **Out-of-sample:** net Sharpe **-0.47**, and **-0.18 before costs**.
- **All 27** threshold settings lose out of sample.
- **Why it fails:**
  - Most "cointegrated" pairs are false positives: an **8.6%** pass rate vs **5%** expected by chance.
  - Only **9%** of pairs stay cointegrated in the next six months.

![Equity curve](outputs/equity_curve_gross_vs_net.png)

## What's inside

| Step | How |
|---|---|
| Universe | 503 S&P 500 stocks; pairs within the same GICS Sub-Industry |
| Cointegration | Engle-Granger + ADF, half-life filter, multiple-testing checks |
| Signal | Frozen hedge ratio, spread z-score, entry, exit, stop-loss and holding limit |
| Backtest | Six-month periods, one-day execution lag, 20 pairs equal-weighted |
| Costs | 5 bps per leg + 2% a year short borrow; sensitivity from 0 to 20 bps |
| Optimization | Grid over p-value, entry, exit, lookback, stop and holding period (2002-2014 only) |
| Validation | Frozen out-of-sample test (2015-2025) + threshold sensitivity |
| Tests | 12 pytest cases, incl. a synthetic mean-reverting "positive control" |

## Project structure

```
data/        prices, constituents, cached cointegration screens
src/         data, selection, backtest, metrics, pipeline, plots
tests/       engine tests + positive control
notebooks/   pairs_trading_analysis.ipynb (main walkthrough)
outputs/     tables and charts
reports/     Pairs_Trading_Report.md
```

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests
python src/pipeline.py     # ~3 min on a fresh run
python src/plots.py
```

## More

- Full write-up: [report](reports/Pairs_Trading_Report.md).
- Key-concepts glossary: Appendix A of the report.
- Project-guide checklist: Appendix B of the report.
- Main limitation: **survivorship bias**, because the universe uses current index members.
