# Pairs Trading with Cointegration on S&P 500 Stocks, 2002-2025

Angelina Huang, December 2026

## Summary

- **Goal:** test whether a cointegration pairs strategy makes money after costs.
- **Setup:** tune on 2002-2014, freeze, then test on 2015-2025.
- **Realism:** every result includes trading costs, short borrow fees and a one-day execution lag.

| | In-sample 2002-2014 | Out-of-sample 2015-2025 |
|---|---:|---:|
| Annual return, before costs | 0.76% | -0.39% |
| Sharpe, before costs | 0.29 | -0.18 |
| Annual return, after costs | 0.17% | -0.97% |
| Sharpe, after costs | 0.08 | -0.47 |
| Annual volatility | 2.77% | 2.02% |
| Max drawdown | -8.5% | -11.7% |
| Trades | 805 | 693 |
| Win rate | 40.9% | 38.8% |
| Trades closed by stop-loss | 54.8% | 57.9% |
| Annual turnover | 6.2x | 6.4x |

**Bottom line**
- The strategy **loses money out of sample, even before costs**.
- **All 27** threshold settings lose.
- **Cause:** most selected pairs are statistical false positives, and their relationships don't last.

## 1. Data

- **Universe:** 503 current S&P 500 stocks with GICS Sub-Industry labels.
  - This means **survivorship bias**: stocks that left the index are missing.
- **Prices:** Yahoo Finance adjusted daily closes, Jan 2000 to Dec 2025 (6,539 trading days).
  - 5 tickers have no data: AES, TECH, FDXF, HONA, VYLR.
- **Coverage:** 365 stocks at the start of 2002, rising to 496 by 2025.
  - A stock enters only once it has a full formation window, so no future data is used.

## 2. Method

**Timeline**
- Each calendar half-year is one trading period.
- Before each period comes a **formation window** of 252 days (126 and 504 were also tested).
- That gives 26 in-sample and 22 out-of-sample periods.

**Finding pairs** (~1,100 tests per period, ~160,000 in total)
- Test every pair **within the same sub-industry**.
- Run the **Engle-Granger test**: regress `log Y` on `log X`, then ADF-test the residual.
  - Ticker order is alphabetical, not picked to get a lower p-value.
- Keep a pair if all three hold:
  - **p-value** below the threshold;
  - **half-life** of 2-40 days;
  - **hedge ratio** `beta` > 0.
- Trade the **20 lowest p-values**, with equal capital each. Idle cash earns nothing.

**Trading rules**
- `z = (spread - formation mean) / formation std`, all frozen during trading.
- **Enter** when `entry <= |z| < stop`.
- **Exit** on any of:
  - `|z| <= exit`;
  - the stop-loss;
  - the max holding period;
  - the end of the period.
- After a stop, the pair can't re-enter until |z| drops below entry.
- A signal at today's close is traded at **tomorrow's close**.
- Dollar split: `1/(1+beta)` in Y and `beta/(1+beta)` in X.

**Costs**
- **5 bps per leg per trade**, covering commission and slippage.
- **2% a year** on the short position to borrow shares.

**Checking the code**
- 12 unit tests cover:
  - entry, exit and stop logic;
  - the execution lag;
  - hand-calculated P&L and costs;
  - no look-ahead.
- **Positive control:** on simulated pairs that truly mean-revert, the engine earns a Sharpe above 1 after costs.
  - So the real-data losses come from the market, not a bug.

## 3. In-sample optimization (2002-2014)

**Method**
- **Step 1:** full grid of p-value {0.01, 0.05, 0.10} x entry {1.5, 2.0, 2.5} x exit {0, 0.25, 0.5}.
- **Step 2:** tune lookback {126, 252, 504}, stop {3, 4, none} and max holding period {20, 60, none}, one at a time.
- **Objective:** in-sample net Sharpe.

**Chosen settings:** p < 0.05, entry 2.5, exit 0.25, stop 4, no holding limit, 252-day lookback.

**What we saw**
- p = 0.05 and 0.10 give **identical** results: over 20 pairs always pass, so only the ranking matters.
- The best net Sharpe is only **0.08**, and **11 of 27** settings are negative even in-sample.
- A tight stop at 3 is the worst setting: Sharpe **-0.39**, with 78% of trades stopped out.

## 4. Out-of-sample results (2015-2025)

**Headline**
- Cumulative loss of **-10.2%** (-0.97% a year); max drawdown **-11.7%**.
- Most of the loss is in **2023** (-5.1%) and **2024** (-2.5%).
- Full 2002-2025 history: $1 grows to **$1.057** before costs but falls to **$0.919** after costs.

**Threshold sensitivity** (27 settings, run after freezing)
- Net Sharpe ranges from **-0.63 to -0.36**.
- Gross Sharpe ranges from **-0.28 to -0.07**.
- No choice of thresholds fixes it.

**Costs**
- Costs take about **0.6% a year**.
- With zero commission and slippage (borrow fees kept), the return is still **-0.66%** a year.
- At 10 bps per leg, the in-sample result also turns negative.

**Execution lag**
- Trading at the same close (no lag) only moves Sharpe from **-0.47 to -0.44**.

## 5. Why there is no edge

**(a) Most "cointegrated" pairs are false positives**
- With no real pairs at all, ~5% would still pass at p < 0.05 by chance.
- Actual pass rate: **8.6%** of 53,800 tests, so ~**58%** of passes are expected to be luck.
- After multiple-testing correction, the number of surviving pairs per period is:
  - **3.1** with Benjamini-Hochberg;
  - **1.2** with Holm;
  - versus the **20** the strategy trades.
- In 2023-2025 the pass rate is **3.4-7.6%**, close to pure chance.

**(b) Relationships don't last**
- Re-testing the 440 out-of-sample pairs on their own six-month trading window: only **9.3%** still pass.
  - Shorter windows have less test power, so this understates persistence a bit.
- The hedge ratio moves by a median **46%**, which confirms the relationship changed.
- That's why **over half** of trades hit the stop-loss.

**(c) Correlation is not cointegration**
- 2015H1 window: the rank correlation between return correlation and p-value is only **-0.09**.
- Of 54 pairs with return correlation above 0.8, only **3** are cointegrated.

**(d) It matches the literature**
- **Gatev et al. (2006):** strong pairs trading returns over 1962-2002.
- **Do and Faff (2010, 2012):** those returns shrank after the 1990s and mostly vanish after costs.
- **Here:** rolling 3-year gross Sharpe is mostly 0-0.8 in 2007-2015, often below 0 after 2015, lowest in 2023-2025.

## 6. Limitations

- **Survivorship bias:** only current members. This usually makes pairs trading look *better* than it was.
- **Prices:** adjusted closes, not real quotes; cost is fixed regardless of size or liquidity.
- **Shorting:** no borrow limits or recalls; cash earns no interest.
- **Holdout:** earlier versions of this project looked at 2015-2025, so it's not a perfectly clean test.
- **Optimization:** step 2 is one pass, not a full grid. The 504-day lookback has one fewer in-sample period.

## 7. Next steps

- Use **point-in-time** index membership to remove survivorship bias.
- Trade only pairs that survive **FDR correction**, even if that means fewer trades.
- Use a **dynamic hedge ratio** (e.g., a Kalman filter).
- Try **Johansen** or two-way Engle-Granger tests that don't depend on direction.

## 8. Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests          # 12 tests
python src/pipeline.py          # screening, optimization, out-of-sample run
python src/plots.py             # charts in outputs/
```

The notebook `notebooks/pairs_trading_analysis.ipynb` walks through every step.
Set `RERUN = True` to recompute.

## Appendix A. Key concepts

| Concept | In one line |
|---|---|
| Log prices and returns | We work with log prices, so the spread is a log price ratio; returns are daily log changes. |
| Correlation vs cointegration | Correlation = returns move together. Cointegration = the price gap keeps closing. Correlation does not imply cointegration (5c). |
| ADF test | Tests for a unit root. A single stock price should look non-stationary; a tradable spread should look stationary. |
| Engle-Granger test | Regress `log Y` on `log X`, then test whether the residual (the spread) is stationary. |
| Hedge ratio | The regression slope `beta`: how much X to hold against Y to cancel the common trend. |
| Z-score | The spread measured in standard deviations, giving scale-free entry and exit levels. |
| Mean reversion and half-life | A stationary spread drifts back to its mean; the half-life says how fast. We keep 2-40 days. |
| Backtesting | Replaying the rules on history using only information available at that time. |
| Transaction costs and slippage | Commission plus the gap between quoted and filled price: 5 bps per leg, plus borrow fees. |
| Sharpe ratio | Annual return divided by annual volatility (cash earns zero here). |
| Maximum drawdown | The biggest peak-to-trough fall of the equity curve. |
| Turnover | Traded value / capital per year. ~6.3x at 5 bps costs ~0.3% a year; borrow adds ~0.3%. |
| In-sample vs out-of-sample | Tune on 2002-2014, then test frozen on 2015-2025 to check the result generalizes. |
| Overfitting | Picking the best of many settings rewards luck. Our best in-sample Sharpe (0.08) didn't survive out of sample. |
| Multiple testing bias | ~1,100 tests at 5% give ~55 false passes per period even with no real pairs (5a). |
| Survivorship bias | Using today's index members skips firms that failed or left, which flatters backtests. |

## Appendix B. Project guide checklist

| Guide item | Where |
|---|---|
| Heatmap or table of candidate pairs | `outputs/pvalue_heatmap.png`, `outputs/selected_pairs.csv` |
| Cointegration p-value table | `outputs/cointegration_pvalues_top30.csv` |
| Spread chart | `outputs/example_pair_spread.png` |
| Z-score chart with thresholds | `outputs/example_pair_zscore.png` |
| Equity curve / portfolio cumulative return | `outputs/equity_curve_gross_vs_net.png` |
| Trade log | `outputs/trade_log.csv` |
| In-sample vs out-of-sample table | `outputs/performance_is_vs_oos.csv` |
| Sharpe, return, volatility, drawdown, win rate, average trade return, turnover | `outputs/performance_is_vs_oos.csv` |
| Entry/exit sensitivity | `outputs/sensitivity_entry_exit_is.png`, `outputs/sensitivity_entry_exit_oos.png`, `outputs/oos_grid_search.csv` |
| Parameter optimization | `outputs/is_grid_search.csv`, `outputs/is_secondary_parameters.csv` |
| Transaction cost assumption | `outputs/cost_sensitivity.csv`, `outputs/cost_sensitivity.png` |
| Does correlation imply cointegration? | **No.** Section 5c, `outputs/correlation_vs_cointegration.png` |
| Do pairs stay cointegrated out of sample? | **Rarely (9%).** Section 5b, `outputs/oos_cointegration_persistence.csv` |
| How sensitive is performance to thresholds? | **A little, but all 27 settings lose.** Section 4 |

## References

1. Engle, R. F. and Granger, C. W. J. (1987). Co-integration and error correction: Representation,
   estimation, and testing. *Econometrica*, 55(2), 251-276.
2. Gatev, E., Goetzmann, W. N. and Rouwenhorst, K. G. (2006). Pairs trading: Performance of a relative-value
   arbitrage rule. *Review of Financial Studies*, 19(3), 797-827.
3. Do, B. and Faff, R. (2010). Does simple pairs trading still work? *Financial Analysts Journal*, 66(4), 83-95.
4. Do, B. and Faff, R. (2012). Are pairs trading profits robust to trading costs? *Journal of Financial
   Research*, 35(2), 261-287.
5. Benjamini, Y. and Hochberg, Y. (1995). Controlling the false discovery rate. *Journal of the Royal
   Statistical Society B*, 57(1), 289-300.
