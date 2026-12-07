# Pairs Trading with Cointegration on S&P 500 Stocks, 2002-2025

Angelina Huang, December 2026

## Summary

This project builds a walk-forward pairs trading strategy on S&P 500 stocks. Pairs are found with
Engle-Granger cointegration tests within GICS sub-industries. Parameters are chosen on 2002-2014 and then
frozen for a 2015-2025 out-of-sample test. All results include transaction costs, short borrowing costs
and a one-session execution lag.

| | In-sample 2002-2014 | Out-of-sample 2015-2025 |
|---|---:|---:|
| Annualized return before costs | 0.76% | -0.39% |
| Sharpe ratio before costs | 0.29 | -0.18 |
| Annualized return after costs | 0.17% | -0.97% |
| Sharpe ratio after costs | 0.08 | -0.47 |
| Annualized volatility | 2.77% | 2.02% |
| Maximum drawdown | -8.5% | -11.7% |
| Trades | 805 | 693 |
| Win rate | 40.9% | 38.8% |
| Share of trades closed by stop-loss | 54.8% | 57.9% |
| Annual turnover (traded notional / capital) | 6.2x | 6.4x |

**The strategy does not make money out of sample, and lower costs would not change that.** The
out-of-sample loss is present before costs. All 27 out-of-sample threshold configurations
lose before and after costs. The diagnosis is statistical: most pairs passing the cointegration screen
are expected false positives, and selected relationships rarely persist into the trading window.

## 1. Data

* **Universe.** 503 current S&P 500 constituents with GICS Sub-Industry labels, from a 2026 snapshot.
  This creates **survivorship bias** because companies that left the index are excluded.
* **Prices.** Yahoo Finance adjusted daily closes (`yfinance`, `auto_adjust=True`), 3 January 2000 to
  31 December 2025, 6,539 sessions. Five tickers have no Yahoo data (AES, TECH, FDXF, HONA, VYLR).
  Overlapping dates match an independent earlier download to within floating-point rounding.
* **Coverage.** 365 tickers have prices at the start of 2002, rising to 496 by 2025. Stocks enter the
  sample once they have a complete formation window; future data are never used for eligibility.

## 2. Method

**Rolling structure.** Each calendar half-year is a trading period. It is preceded by a formation window
of 252 sessions (126 and 504 were also tested), giving 26 in-sample and 22 out-of-sample periods.

**Pair screening.** Within every GICS Sub-Industry, every pair is tested (about 1,100 tests per
period, 160,000 in total across three lookbacks). For each pair:

* Engle-Granger test of `log Y` on `log X` with an intercept, with ADF lags selected by AIC (maximum 5).
  Ticker order is fixed alphabetically, not chosen to minimize the p-value.
* OLS hedge ratio `beta`, intercept `alpha`, and the spread's mean and standard deviation.
* Half-life of mean reversion from an AR(1) regression on the spread.

Pairs pass when the p-value is below the threshold, the half-life is 2-40 sessions and `beta > 0`.
The 20 pairs with the lowest p-values are traded with equal capital. Unused capital earns zero.

**Signal and execution.** `z = (spread - formation mean) / formation std`, with all parameters frozen in
the trading window. Enter when `entry <= |z| < stop`. Exit on reversion to `|z| <= exit`, at the stop,
after the maximum holding period, or at the end of the period. After a stop, a pair cannot re-enter
until `|z|` falls below the entry level. Signals at close *t* execute at close *t+1*. Entry notional is
split `1/(1+beta)` in Y and `beta/(1+beta)` in X, and share units are then held fixed.

**Costs.** 5 bps of traded notional per leg per execution for commission plus slippage, and 2% a year
on short market value for borrowing, accrued by calendar day.

**Verification.** Twelve unit tests cover the entry, exit and stop state machine, the execution lag,
hand-calculated profit and cost, calendar-day borrow accrual, absence of look-ahead, cointegration test
behaviour and half-life estimation. A **positive control** simulates truly cointegrated
Ornstein-Uhlenbeck pairs, and the engine earns a Sharpe ratio above 1 after costs. The real-data losses
therefore reflect the data rather than an implementation error.

## 3. In-sample parameter optimization (2002-2014)

Objective: in-sample net Sharpe ratio. Stage 1 is a full grid over the p-value threshold
{0.01, 0.05, 0.10}, entry {1.5, 2.0, 2.5} and exit {0, 0.25, 0.5}. Stage 2 varies, one at a time, the
lookback {126, 252, 504}, stop {3, 4, none} and maximum holding period {20, 60, none}.

**Frozen configuration:** p < 0.05, entry 2.5, exit 0.25, stop 4, no holding limit, 252-session lookback.

Observations:

* p-value thresholds of 0.05 and 0.10 give **identical** results. More than 20 pairs pass in every period,
  so the threshold does not bind and only the ranking matters.
* The best in-sample net Sharpe ratio is only 0.08. Eleven of the 27 stage-1 configurations
  have negative in-sample net Sharpe ratios.
* A tighter stop at 3 is the worst setting, with a net Sharpe ratio of -0.39 and 78% of trades stopped.
  Removing the stop changes little. Many spreads keep diverging after entry.

## 4. Out-of-sample results (2015-2025)

The frozen configuration loses 10.2% cumulatively (-0.97% a year), with a -11.7% maximum drawdown.
Over the full 2002-2025 history, $1 grows to $1.057 before costs and falls to $0.919 after costs. Most
of the out-of-sample loss occurs in 2023-2024 (-5.1% and -2.5% after costs).

**Sensitivity analysis.** The out-of-sample grid was run after freezing and was not used for selection.
Across 27 configurations, the net Sharpe ratio ranges from -0.63 to -0.36 and the gross Sharpe ratio from
-0.28 to -0.07. The conclusion does not depend on the thresholds chosen.

**Costs.** Cost drag is about 0.6% of capital a year. With zero commission and slippage (borrow
fees kept) the out-of-sample annual return is still -0.66%; before all costs it is -0.39%. At 10 bps the in-sample result also turns negative.

**Execution lag.** Same-close execution (lag 0) improves the out-of-sample Sharpe ratio only from
-0.47 to -0.44, so the result does not depend on the conservative one-day delay.

## 5. Why the edge is missing

**(a) False discoveries dominate the screen.** If no pair were truly cointegrated, about 5% of tests would
still pass at p < 0.05. Of the 53,800 tests, 8.6% pass, so roughly 58% of passing pairs would be expected
by chance. Benjamini-Hochberg false discovery rate control leaves an average of only **3.1 pairs per period**,
and Holm correction leaves 1.2, while the strategy trades 20. In 2023-2025 the pass rate is
3.4-7.6% per period, close to the chance level.

**(b) Relationships rarely persist.** Re-testing the 440 out-of-sample pairs on their own six-month
trading windows, only **9.3%** still have p < 0.05. Shorter windows have less statistical power, so this
understates persistence somewhat. However, the median absolute change in the hedge ratio is 46%, which
also indicates that the formation relationship did not hold. Over half of all trades close at the stop.

**(c) Correlation is not cointegration.** In the 2015H1 formation window, the rank correlation between return
correlation and Engle-Granger p-value is only -0.09. Of 54 pairs with return correlation above 0.8, only 3
are cointegrated at 5%.

**(d) Consistency with the literature.** Gatev, Goetzmann and Rouwenhorst (2006) report large excess
returns from 1962-2002. Do and Faff (2010, 2012) show that these returns declined sharply after the 1990s
and are largely eliminated by realistic trading costs. The rolling three-year gross Sharpe ratio here
is mostly between 0 and 0.8 from 2007 to 2015. After 2015 it falls below zero repeatedly, reaching its
lowest levels in 2023-2025, which is consistent with continued decline.

## 6. Limitations

* **Survivorship bias.** A current-constituent universe excludes companies that left the index. This
  usually overstates pairs trading returns, because failed firms often cause permanent divergence.
* **Prices.** Adjusted closes are research prices, not executable quotes. Constant per-leg costs ignore
  size, liquidity and time-varying spreads.
* **Shorting.** Borrow availability and recalls are not modelled. Cash earns no interest.
* **Holdout independence.** Earlier versions of this project examined 2015-2025. It is a
  chronological holdout for this pipeline, but not a fully independent one.
* **Optimization.** Stage 2 is a single coordinate pass, not a full factorial search. The 504-session
  lookback has one fewer in-sample period because data begin in 2000.

## 7. Possible extensions

* Point-in-time index membership to remove survivorship bias.
* FDR-controlled selection that trades only statistically supported pairs, accepting fewer trades.
* Dynamic hedge ratios, for example a Kalman filter, to address the hedge-ratio instability in section 5(b).
* Johansen tests or symmetric Engle-Granger tests that do not depend on regression direction.

## 8. Reproduction

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests          # 12 tests, including the positive control
python src/pipeline.py          # screening (cached in data/screens), optimization, out-of-sample run
python src/plots.py             # figures in outputs/
```

`notebooks/pairs_trading_analysis.ipynb` walks through every step and reads the saved outputs. Set
`RERUN = True` to recompute them.

## Appendix A. Key concepts

| Concept | Meaning and role in this project |
|---|---|
| Log prices and returns | Prices are modelled in logs, so the hedge ratio links percentage moves and the spread is a log price ratio. Daily returns are differences of log prices. |
| Correlation vs cointegration | Correlation describes co-movement of **returns**; cointegration says a combination of **price levels** is stationary, so a gap tends to close. High correlation does not imply cointegration (section 5c). |
| ADF test | Augmented Dickey-Fuller test of a unit root. Individual log prices should fail to reject (non-stationary); a tradable spread should reject (stationary). |
| Engle-Granger test | Two steps: regress `log Y` on `log X` by OLS, then test the residual (the spread) for a unit root with ADF-type critical values. |
| Hedge ratio | The OLS slope `beta`. Holding one dollar-unit of Y against `beta` units of X removes the common trend and leaves the spread. |
| Z-score | The spread measured in formation-period standard deviations. It turns the spread into a scale-free signal for entry and exit thresholds. |
| Mean reversion and half-life | A stationary spread drifts back to its mean. The AR(1) half-life measures how fast; pairs reverting in under 2 or over 40 sessions are excluded. |
| Backtesting | Replaying the rules on history using only information available at each date: frozen formation parameters and a one-session execution lag. |
| Transaction costs and slippage | Commission plus the gap between the observed price and the achieved fill, modelled as 5 bps per leg per execution, plus short borrow fees. |
| Sharpe ratio | Annualized mean daily return divided by annualized volatility. Cash earns zero, so no risk-free rate is subtracted. |
| Maximum drawdown | Largest peak-to-trough fall of the cumulative equity curve. |
| Turnover | Traded notional divided by capital per year. It drives cost drag: about 6.3x turnover at 5 bps costs about 0.3% a year, and short borrow adds about 0.3%. |
| In-sample vs out-of-sample | Parameters are chosen on 2002-2014 only and then frozen; 2015-2025 measures whether the choice generalizes. |
| Overfitting | Choosing among many configurations rewards luck. The best in-sample Sharpe of 0.08 out of 27 configurations is consistent with noise, and it did not survive out of sample. |
| Multiple testing bias | Testing about 1,100 pairs per period at 5% produces about 55 false passes even with no real relationships. Section 5a quantifies this with Benjamini-Hochberg and Holm corrections. |
| Survivorship bias | Using today's index members excludes firms that failed or were removed, which tends to flatter backtests. |

## Appendix B. Coverage of the project guide

| Guide item | Where it is delivered |
|---|---|
| Heatmap or table of candidate pairs | `outputs/pvalue_heatmap.png`, `outputs/selected_pairs.csv` |
| Cointegration p-value table | `outputs/cointegration_pvalues_top30.csv` |
| Spread chart | `outputs/example_pair_spread.png` |
| Z-score chart with thresholds | `outputs/example_pair_zscore.png` |
| Backtest equity curve and portfolio cumulative return | `outputs/equity_curve_gross_vs_net.png` |
| Trade log | `outputs/trade_log.csv` |
| In-sample vs out-of-sample table | `outputs/performance_is_vs_oos.csv` |
| Sharpe, return, volatility, drawdown, win rate, average trade return, turnover | `outputs/performance_is_vs_oos.csv` |
| Entry/exit threshold sensitivity | `outputs/sensitivity_entry_exit_is.png`, `outputs/sensitivity_entry_exit_oos.png`, `outputs/oos_grid_search.csv` |
| Parameters optimized (p-value, entry, exit, lookback, stop, holding period) | `outputs/is_grid_search.csv`, `outputs/is_secondary_parameters.csv` |
| Transaction cost assumption | `outputs/cost_sensitivity.csv`, `outputs/cost_sensitivity.png` |
| Does high correlation imply cointegration? | Section 5c, `outputs/correlation_vs_cointegration.png`. No. |
| Do pairs remain cointegrated out of sample? | Section 5b, `outputs/oos_cointegration_persistence.csv`. Rarely (9%). |
| How sensitive is performance to thresholds? | Section 4. Levels shift a little, but all 27 configurations lose out of sample. |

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
