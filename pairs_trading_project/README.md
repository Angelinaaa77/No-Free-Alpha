# Pairs Trading with Cointegration on S&P 500 Stocks

This project builds and tests a walk-forward statistical arbitrage strategy for S&P 500 stocks from 2002
to 2025. Parameters are optimized on 2002-2014 and frozen for an out-of-sample test on 2015-2025.

**Result.** The strategy earns a small return before costs in-sample (net Sharpe 0.08) and loses out
of sample (net Sharpe -0.47, gross Sharpe -0.18). All 27 out-of-sample threshold configurations
lose. The project explains the failure: most pairs passing the cointegration screen are expected false
positives (8.6% pass rate against a 5% chance level), and only 9% of selected pairs remain
cointegrated during the following six months.

![Equity curve](outputs/equity_curve_gross_vs_net.png)

## What is inside

| Step | Implementation |
|---|---|
| Universe | 503 current S&P 500 stocks, pairs within the same GICS Sub-Industry |
| Cointegration testing | Engle-Granger with AIC lag selection, ADF, half-life filter, multiple-testing diagnostics |
| Signal | Frozen OLS hedge ratio, spread z-score, entry, exit, stop-loss and holding limit |
| Backtest | Rolling six-month periods, one-session execution lag, 20-pair equal-weight portfolio |
| Transaction costs | 5 bps per leg per execution and 2% annual short borrow, with cost sensitivity from 0 to 20 bps |
| Parameter optimization | Grid over p-value, entry, exit, lookback, stop and holding period on 2002-2014 only |
| Out-of-sample validation | Frozen configuration on 2015-2025, with an out-of-sample threshold sensitivity grid |
| Tests | 12 pytest cases, including a synthetic Ornstein-Uhlenbeck positive control |

## Project structure

```
data/        price snapshot, constituents, cached cointegration screens
src/         data.py, selection.py, backtest.py, metrics.py, pipeline.py, plots.py
tests/       engine correctness tests and positive control
notebooks/   pairs_trading_analysis.ipynb, full guided analysis
outputs/     tables and figures
reports/     Pairs_Trading_Report.md
```

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests
python src/pipeline.py     # about 3 minutes with an empty screen cache
python src/plots.py
```

Then open the notebook with the project kernel. Full results and limitations are in the
[report](reports/Pairs_Trading_Report.md), which also contains a glossary of key concepts (Appendix A) and
a checklist mapping every item of the project guide to its output (Appendix B). The main limitation is survivorship bias from using current
index constituents.
