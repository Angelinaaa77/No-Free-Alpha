# Fama-French Multi-Factor Model and Factor Strategy: Final Report

Two stages: (1) replicate the Fama-French factor models and test how well they explain US stock returns; (2) design new factors for the S&P 500, blend them into a score and backtest a long-short strategy honestly.

## Summary

| | Result |
|---|---|
| SMB / HML rebuilt from 6 portfolios | correlation **1.000** with the published factors (1926-2026) |
| R², 25 size × value portfolios | CAPM **0.73** → FF3 0.91 → FF5 + MOM **0.92** |
| Mean abs alpha, 25 portfolios | CAPM **2.3%/yr** → FF5 + MOM **1.0%/yr** (GRS still rejects) |
| New factor: Defensive Quality (beta-neutral, net of 10 bps) | **Sharpe 0.40**, 4.3%/yr, max drawdown −30%, turnover 8%/month |
| Same factor, in vs out of sample | Sharpe **0.93** (2011-2018) → **0.13** (2019-2026) |
| Alpha vs FF5 + MOM | 2.0%/yr, **t = 1.1**: mostly repackaged profitability (RMW beta 0.94) |
| Survivorship bias, S&P 500 2011-2026 | today's members earned **17.5%/yr** vs **13.6%** for the real point-in-time index |

- **Multi-factor models clearly beat CAPM,** but no model prices everything. Small growth stocks and industries stay mispriced.
- **The new factor works across all 10 industries and survives high costs,** but most of it is known profitability exposure, and its in-sample Sharpe fell by 85% out of sample.
- **Getting the data right mattered more than the signal.** On a survivorship-biased universe the same factor has Sharpe −0.08; without beta hedging, −0.15.

## Data

| Source | What | Use |
|---|---|---|
| Ken French Data Library (via `pandas-datareader`) | Mkt-RF, SMB, HML, RMW, CMA, Mom, RF; 6 and 25 size × B/M portfolios; 10 industries; decile sorts on B/M, E/P, OP, INV, variance, prior return; SIC → 12-industry map | Stage 1; survivorship-free check |
| Yahoo Finance (`yfinance`) | daily adjusted and split-adjusted closes, splits, 1999-2026 | returns, momentum, volatility, beta, market cap |
| SEC EDGAR XBRL company facts | 10-K net income, equity, assets, liabilities, operating income; share counts; SIC codes | point-in-time fundamentals |
| github.com/fja05680/sp500 | daily S&P 500 member lists since 1996 | point-in-time universe |

- **Stage 1:** Jul 1963 - Oct 2026, 760 months. Test assets: 25 size × B/M portfolios, 10 industries, the 10 stocks from the CAPM project.
- **Stage 2:** Jan 2011 - Oct 2026, 190 months, 629 companies (500 current + 129 former members still on Yahoo).

## Theory

### Factor models

| Model | Excess return $r_i - r_f$ explained by |
|---|---|
| CAPM | $\alpha + \beta_M (r_m - r_f) + \varepsilon$ |
| Fama-French 3 | CAPM + $s \cdot SMB + h \cdot HML$ |
| Carhart 4 | FF3 + $m \cdot MOM$ |
| Fama-French 5 | FF3 + $r \cdot RMW + c \cdot CMA$ |

- **CAPM:** only market risk is priced; expected excess return = beta × market premium.
- **Fama-French 3:** small and cheap (high book-to-market) stocks earn more than CAPM predicts, so size (SMB) and value (HML) are added.
- **Carhart:** adds momentum (MOM), past 12-month winners minus losers, skipping the last month.
- **Fama-French 5:** adds profitability (RMW, robust minus weak) and investment (CMA, conservative minus aggressive). HML becomes partly redundant (corr with CMA 0.68).

### Estimation and testing

- **Excess return:** return minus the risk-free rate (1-month T-bill).
- **OLS:** picks alpha and betas that minimise the sum of squared residuals.
- **Factor exposure (beta):** sensitivity to a factor. A beta of 1.0 on HML means the asset gains 1% when value beats growth by 1%.
- **Alpha:** the intercept, the return the factors cannot explain. A correct model gives alpha = 0.
- **t-statistic and p-value:** t = estimate / standard error; p = chance of seeing |t| this large if the true value were zero. Significant at p < 0.05 (|t| > 1.96).
  - Errors are Newey-West (HAC, 6 lags), because residuals are heteroskedastic (Breusch-Pagan rejects for 8 of 12 assets).
- **GRS test:** joint test that all N alphas are zero, $\frac{T-N-K}{N}\cdot\frac{\hat\alpha'\hat\Sigma^{-1}\hat\alpha}{1+\bar f'\hat\Omega^{-1}\bar f} \sim F(N, T-N-K)$.
- **R²:** share of return variance the factors explain. Out-of-sample R² uses betas from the past 60 months only.

### Portfolios and backtesting

- **Portfolio sorting:** rank stocks on a characteristic each month and split them into quintiles.
- **Long-short portfolio:** long the top quintile, short the bottom. It is self-financing, so its return is already an excess return.
- **Beta-neutral:** scale the long leg by 1/β_long and the short leg by 1/β_short, so the portfolio has no market exposure.
- **Sharpe ratio:** mean excess return / volatility, annualised with √12.
- **Maximum drawdown:** largest peak-to-trough fall in cumulative value.
- **Turnover:** share of the book traded each month, Σ|w_new − w_drifted| / (2 × gross exposure).
- **Transaction costs:** 10 bps per dollar traded (one way), with a 0-50 bps sensitivity.
- **Backtesting bias:**
  - **look-ahead bias:** using data not yet public. Fixed with SEC filing dates and month-t signals for month-t+1 returns;
  - **survivorship bias:** testing only firms that survived to today. Fixed with point-in-time membership;
  - **data snooping:** choosing the design that looked best in the same data. Fixed with a 2011-2018 / 2019-2026 split.

## Stage 1: replication

### Factors

| Factor | Mean %/yr | Sharpe | t-stat | Max drawdown |
|---|---|---|---|---|
| MKT | 7.2 | 0.47 | 3.7 | −56% |
| SMB | 2.2 | 0.21 | 1.7 | −57% |
| HML | 3.6 | 0.35 | 2.8 | −58% |
| RMW | 2.9 | 0.37 | 2.9 | −42% |
| CMA | 3.0 | 0.42 | 3.3 | −28% |
| MOM | 7.1 | 0.49 | 3.9 | −58% |

- Every premium is positive since 1963; **size is not significant**.
- **They have faded:** HML Sharpe 0.61 (1963-93) → −0.03 (2010-26); SMB 0.38 → −0.11. Only the market improved.

![Factor cumulative returns](../outputs/factor_cumulative.png)

### Replication of SMB and HML

- Built from the 6 size × B/M portfolios: SMB = avg(3 small) − avg(3 big); HML = avg(2 value) − avg(2 growth).
- **Correlation 1.000, max gap 0.005% a month** (rounding) over 1,204 months.

### Model comparison

| Average R² | CAPM | FF3 | Carhart | FF5 | FF5 + MOM |
|---|---|---|---|---|---|
| 25 size × B/M portfolios | 0.73 | 0.91 | 0.91 | 0.92 | 0.92 |
| 10 industries | 0.62 | 0.65 | 0.66 | 0.68 | 0.68 |
| 10 stocks | 0.22 | 0.28 | 0.29 | 0.32 | 0.33 |

| 25 portfolios | CAPM | FF3 | Carhart | FF5 | FF5 + MOM |
|---|---|---|---|---|---|
| Mean abs alpha, %/yr | 2.33 | 1.07 | 0.99 | 1.09 | 0.99 |
| Significant alphas (of 25) | 9 | 6 | 6 | 7 | 5 |
| GRS p-value | <0.001 | <0.001 | <0.001 | <0.001 | <0.001 |

![Alphas of the 25 portfolios](../outputs/alpha_grid_25.png)

- **SMB and HML do the heavy lifting:** R² 0.73 → 0.91. RMW, CMA and MOM add only ~0.01.
- **Small growth is the anomaly no model fixes:** −6.3%/yr under CAPM, still −3.3%/yr under FF5.
- **Industries:** CAPM passes GRS (p = 0.15), every multi-factor model fails. Factors built on size/value sorts can misprice other portfolios.
- **Out of sample** (rolling 60-month betas): portfolios keep R² 0.91; for single stocks FF3 is best (0.29) and extra factors lower it to 0.23.

### Single stocks (FF5 + MOM, Feb 1999 - Oct 2026; GOOG from 2004)

| Stock | Alpha %/yr | t | MKT | HML | RMW | CMA | R² |
|---|---|---|---|---|---|---|---|
| AAPL | 23.1 | 3.7 | 1.22 | −0.65 | 0.26 | −0.49 | 0.36 |
| AMZN | 18.7 | 2.9 | 1.27 | −1.01 | −0.14 | −0.36 | 0.36 |
| GOOG | 13.1 | 2.3 | 1.09 | 0.05 | 0.08 | −1.12 | 0.35 |
| JPM | 6.3 | 1.8 | 1.04 | 1.01 | −0.70 | −0.29 | 0.61 |
| PG | −0.2 | −0.1 | 0.52 | −0.27 | 0.42 | 0.88 | 0.22 |

- **Alpha survives for the tech winners** (AAPL, AMZN, GOOG) in every model.
- **JNJ's significant CAPM alpha (5.7%/yr, t = 2.1) shrinks to 2.3% (t = 0.9)** once RMW and CMA are added; PG's 4.7% goes to zero. It was profitability and conservative investment, not skill.

### Risk and stability

![Risk decomposition](../outputs/risk_decomposition.png)

- **The market dominates risk:** 8-41% of a stock's variance, 41-89% of an industry's. Each style factor adds ≤ 11%.
- **Firm-specific risk is 39-83% of a single stock's variance.**
- **Betas drift:** JPM's HML beta rose from 0.8 to 2.1 in 2008-2013 while its market beta fell to 0.2 (see `outputs/rolling_betas.png`).
- **Residuals** have fat tails (Jarque-Bera rejects for all) and changing variance, but almost no autocorrelation (Durbin-Watson ≈ 2).

## Stage 2: new factor ideas

### Design

- **Universe:** S&P 500 members *at each month-end*: current members from their add date, plus 129 former members while they were in the index.
- **8 factors:** momentum (12-1), low volatility (1-year), value (B/M), earnings yield, profitability (operating income / assets), ROE, low debt-to-equity (liabilities / equity), low investment (asset growth).
- **Scores:** monthly cross-sectional percentile ranks. Composites average their parts' ranks.
  - **Blend** = value + momentum + quality + low volatility, fixed in advance.
- **Portfolio:** long top 20%, short bottom 20%, equal weight, monthly rebalance, 10 bps per dollar traded.
- **Validation:** construction and factor choice use 2011-2018 only. 2019-2026 is untouched until the end.

### Survivorship bias

| Equal-weight return, %/yr | Naive (today's members) | Point-in-time |
|---|---|---|
| All stocks | 17.5 | 13.6 |
| Most volatile quintile | 27.5 | 16.7 |
| Least volatile quintile | 12.8 | 12.2 |

- Today's members include stocks that joined the index *because* they soared (e.g. NVDA, TSLA were small and volatile in 2011).
- **The bias is biggest for risky stocks,** so it penalises any strategy that shorts them.

### Construction (in sample decides)

| Average Sharpe over 11 factors | In sample 2011-18 | Out of sample 2019-26 |
|---|---|---|
| plain dollar-neutral | −0.11 | −0.09 |
| sector-neutral (FF12) | −0.17 | −0.16 |
| **beta-neutral** | **+0.08** | **+0.07** |
| sector + beta-neutral | +0.06 | +0.01 |

- A plain low-volatility long-short has market beta −0.67: in a bull market it loses on beta, not on the signal.
- **Rule:** keep factors with beta-neutral in-sample Sharpe > 0.3 → **low volatility (0.76), ROE (0.66), profitability (0.54)** → averaged into **Defensive Quality**.

### Results (beta-neutral, net of costs, Jan 2011 - Oct 2026)

| Factor | Return %/yr | Sharpe | IS | OOS | Max DD | Turnover | Alpha t (FF6) |
|---|---|---|---|---|---|---|---|
| **Defensive Quality** | 4.3 | **0.40** | 0.93 | **0.13** | −30% | 8% | 1.1 |
| Blend | 2.3 | 0.24 | 0.33 | 0.20 | −24% | 20% | −0.3 |
| Low volatility | 5.4 | 0.36 | 0.76 | 0.15 | −41% | 9% | 0.5 |
| ROE | 2.8 | 0.39 | 0.66 | 0.22 | −19% | 7% | 1.4 |
| Profitability | 2.1 | 0.26 | 0.54 | 0.10 | −26% | 6% | 1.1 |
| Momentum | −0.5 | 0.03 | −0.06 | 0.10 | −36% | 27% | −1.3 |
| Value | −2.0 | −0.09 | −0.58 | 0.15 | −56% | 11% | −0.2 |

![Cumulative performance vs the S&P 500](../outputs/cumulative_vs_sp500.png)

| vs S&P 500 | Return %/yr | Sharpe | Max DD |
|---|---|---|---|
| Defensive Quality, long-short | 4.3 | 0.40 | −30% |
| Defensive Quality, long-only top 20% | 12.9 | 0.88 | −20% |
| Equal-weight S&P 500 universe | 13.1 | 0.78 | −27% |
| S&P 500 (SPY) | 14.0 | 0.90 | −24% |

- **Long-short:** a market-neutral diversifier (correlation −0.10 with the S&P 500), not a market beater.
- **Long-only:** same Sharpe as the S&P 500 with a smaller drawdown, and better than the equal-weight universe.

![Monthly returns](../outputs/monthly_heatmap.png)

- Best years 2011 (+27%) and 2021 (+16%); worst 2025 (−13%) and 2016 (−9%), both junk rallies.

### Turnover and costs

| Net Sharpe at cost (bps) | 0 | 10 | 20 | 50 |
|---|---|---|---|---|
| Defensive Quality | 0.44 | 0.40 | 0.37 | 0.27 |
| Blend | 0.32 | 0.24 | 0.16 | −0.07 |
| Momentum | 0.12 | 0.03 | −0.05 | −0.32 |

- Slow fundamental signals (8% turnover) survive costs; momentum (27%) does not.

### Is it a repackaged factor?

| Regression on FF5 + MOM | Alpha %/yr | t | R² | MKT | SMB | HML | RMW | CMA | MOM |
|---|---|---|---|---|---|---|---|---|---|
| Defensive Quality | 2.0 | 1.1 | 0.57 | 0.05 | 0.05 | −0.53 | 0.94 | 0.38 | 0.22 |
| same, 2019-2026 | 0.0 | 0.0 | 0.57 | | | | | | |

- **Mostly yes:** high-profitability, growth-tilted, low-beta stocks, which RMW and HML already capture. Alpha is not significant.
- My stock-level momentum and value correlate 0.85 and 0.80 with Fama-French MOM and HML.

### Robustness

- **Sectors:** beta-neutral within-industry long-short is positive in **all 10** FF12 industries (Sharpe 0.09 energy to 0.70 health care).
- **Weighting:** value-weighted Sharpe 0.41 (OOS 0.28); terciles 0.47.
- **Time:** rolling 36-month Sharpe from +1.5 (2020) to −0.8 (2026); out-of-sample volatility almost doubled (8% → 14%).
- **Long history, no survivorship bias (Ken French deciles, all US stocks):**

| Decile spread Sharpe | 1963-1990 | 1991-2010 | 2011-2026 |
|---|---|---|---|
| Momentum | 1.09 | 0.36 | 0.24 |
| Value (B/M) | 0.44 | 0.42 | −0.07 |
| Earnings yield | 0.33 | 0.45 | −0.24 |
| Low investment | 0.47 | 0.50 | −0.05 |
| **Profitability** | 0.10 | 0.24 | **0.26** |
| Low volatility (raw) | 0.42 | 0.03 | 0.04 |

- Classic premiums faded after 2010; **profitability is the only one that got stronger**, matching the Stage 2 result.

## Guide questions

| Question | Answer |
|---|---|
| Does the multi-factor model explain returns better than CAPM? | **Yes:** R² 0.73 → 0.92 and mean abs alpha 2.3% → 1.0%/yr on the 25 portfolios. |
| Which factors dominate the portfolio's risk? | **The market** (8-41% of stock variance, 41-89% of industry variance). |
| Is alpha still significant after adding factors? | **Jointly, yes** (GRS rejects; small growth −3%/yr). Individually it vanishes for PG and JNJ but not for AAPL, AMZN, GOOG. |
| Does the new factor work out of sample? | **Weakly:** Sharpe 0.93 → 0.13. |
| Is performance robust across sectors and time periods? | **Across sectors yes; across time no.** |
| How much turnover does the strategy require? | **8% a month** for Defensive Quality; 27% for momentum. |
| Does transaction cost remove the excess return? | **No** for Defensive Quality (0.27 at 50 bps); **yes** for momentum (negative from 20 bps). |
| Is the factor just a repackaged version of value, momentum or size? | **Mostly repackaged profitability (RMW) plus low beta;** alpha t = 1.1. |

## Expected outputs checklist

| Guide output | Where |
|---|---|
| Regression table, CAPM vs Fama-French | `outputs/regressions_*.csv`, notebook 6.1 |
| Alpha and factor beta estimates | notebook 6.2, `outputs/alpha_grid_25.png` |
| R-squared comparison | `outputs/r2_comparison.png`, `outputs/r2_stocks.png`, `outputs/oos_r2.csv` |
| Rolling factor exposure charts | `outputs/rolling_betas.png` |
| Factor return cumulative performance | `outputs/factor_cumulative.png`, `outputs/french_long_short.png` |
| Long-short portfolio backtest | `outputs/factor_backtests.csv`, notebook 12 |
| Sharpe ratio, volatility, max drawdown | `outputs/factor_backtests.csv`, `outputs/performance_vs_sp500.csv` |
| Monthly return heatmap | `outputs/monthly_heatmap.png` |
| Drawdown chart | `outputs/drawdowns.png` |
| Turnover chart | `outputs/turnover.png`, `outputs/cost_sensitivity.png` |
| Factor correlation matrix | `outputs/factor_correlation.png`, `outputs/factor_correlation_new_vs_ff.png`, `outputs/signal_correlation.png` |
| Performance comparison vs S&P 500 | `outputs/cumulative_vs_sp500.png` |

## Limitations

- **Missing delisted firms:** ~170 members of 2010 were later acquired or went bankrupt and have no free price data. CRSP would include them with delisting returns.
- **Ticker-based lookup:** former members are matched to SEC filings by today's ticker; reused tickers are screened out by price coverage, but a few mismatches may remain.
- **Prices:** Yahoo adjusted closes, not tradable quotes. Costs are a flat 10 bps; no short-borrow fees or market impact.
- **Short sample:** 16 years gives t-stats around 1 for a Sharpe of 0.4. A real research process would need a longer, cleaner universe.
- **Analyst revisions** were not tested: I/B/E/S data is not free.
