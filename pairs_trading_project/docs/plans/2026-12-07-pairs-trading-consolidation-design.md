# Pairs Trading Consolidation Design

Date: 7 December 2026

## Motivation

A diagnostic probe of a standard Gatev-style rolling pairs portfolio on S&P 500
stocks (2016-2025) returned approximately zero before costs and negative after
costs. Earlier work accumulated many ablation studies around this null result.
The project is consolidated into one pipeline whose headline question is
whether, and when, the classic pairs trading edge disappeared.

## Scope

- Universe: current S&P 500 constituents; pairs formed only within the same
  GICS Sub-Industry. Survivorship bias is disclosed.
- Data: Yahoo Finance adjusted daily close, 2000-2025.
- Rolling structure: calendar half-year trading periods, each preceded by a
  252-session formation window.
- Selection: Engle-Granger p-value below threshold, half-life in [2, 40] days,
  positive hedge ratio; top 20 pairs ranked by p-value.
- Signal: z-score of the formation-period OLS spread, all parameters frozen
  during trading. Signal at close t, execution at close t+1.
- Exits: mean exit, stop-loss, maximum holding period, end of trading window.
- Costs: 5 bps per leg per trade (commission plus slippage), 2% annual borrow
  on the short leg.
- Parameter optimization: grid search on 2002-2014 (in-sample), frozen
  configuration evaluated on 2015-2025 (out-of-sample). 2015-2025 was studied
  in earlier work, so it is a chronological rather than pristine holdout.
- Headline analyses: gross versus net returns by year, rolling three-year
  Sharpe ratio, cost sensitivity, out-of-sample cointegration persistence.

## Structure

```
data/  src/  tests/  notebooks/  outputs/  reports/  README.md  requirements.txt
```

`src/` modules: `data.py`, `selection.py`, `backtest.py`, `metrics.py`,
`plots.py`, plus a `pipeline.py` runner. One analysis notebook.

## Testing

pytest covers: z-score uses formation data only, one-day execution lag, cost
accounting matches hand calculation, and a synthetic Ornstein-Uhlenbeck pair
(positive control) produces positive returns.

## Legacy material

Earlier studies were backed up to
`../_backups/pairs_trading_legacy_2026-12-07.tar.gz` and removed from the
project folder.
