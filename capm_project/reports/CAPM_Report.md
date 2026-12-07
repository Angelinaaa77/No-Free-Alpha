# CAPM Analysis Report: 10 U.S. Stocks (2015-2025)

## Summary

- **Goal:** estimate each stock's market beta and test whether CAPM explains its returns.
- **Data:** 10 stocks from 10 sectors, S&P 500 as the market, 3-month T-bill as the risk-free rate, 2,764 trading days.
- **Bottom line:**
  - CAPM gets the **direction** right: higher-beta sectors earned more.
  - It **fails** on three fronts:
    1. alpha for growth stocks;
    2. time-varying beta;
    3. fat-tailed residuals.

## 1. Theory in brief

$$ R_{i,t} - R_{f,t} = \alpha_i + \beta_i (R_{m,t} - R_{f,t}) + \varepsilon_{i,t} $$

| Term | Meaning |
|---|---|
| Beta ($\beta$) | Sensitivity to the market. $\beta > 1$ amplifies market moves; $\beta < 1$ dampens them. |
| Alpha ($\alpha$) | Return the market can't explain. CAPM predicts **0**. |
| Excess return | Return minus the risk-free rate: the reward for taking risk. |
| R-squared | Share of a stock's variance explained by the market. |
| Systematic vs idiosyncratic risk | Beta risk can't be diversified away; residual risk can. Only beta risk should be rewarded. |
| Simple vs log returns | Simple returns, $(P_t - P_{t-1}) / P_{t-1}$, are used here; log returns are nearly identical day to day. |
| OLS | Fits the line that minimizes squared errors; unbiased under the standard Gauss-Markov assumptions. |
| Durbin-Watson | Tests residual autocorrelation; about 2 means none. |
| Jarque-Bera | Tests residual normality (skewness 0, kurtosis 3). |

## 2. Data

| Data | Source | Identifier |
|---|---|---|
| Stock prices (adjusted close) | Yahoo Finance (`yfinance`) | AAPL, JPM, AMZN, XOM, CAT, JNJ, PG, NEE, AMT, GOOG |
| Market index | Yahoo Finance | `^GSPC` (S&P 500) |
| Risk-free rate | FRED | `DGS3MO` (3-month T-bill) |

## 3. Method

1. **Pick stocks:** one from each of 10 GICS sectors, to get a wide spread of betas.
2. **Get prices:** adjusted closes for 2015-2025, with no missing values.
3. **Returns:** daily simple returns.
4. **Risk-free rate:** annual % converted to daily decimal ($\div 100 \div 252$), forward-filled to trading days.
5. **Regress:** each stock's excess return on the market's excess return (OLS).
6. **Diagnose:**
   - scatter and residual plots;
   - rolling 60-day beta;
   - Security Market Line;
   - pre- vs post-COVID betas;
   - daily vs monthly data.

## 4. Results

### Beta and alpha

| Stock | Sector | Beta | Alpha (daily) | Alpha p-value | R² |
|---|---|---:|---:|---:|---:|
| AAPL | Technology | 1.2033 | 0.0005 | **0.0482** | 0.558 |
| AMZN | Consumer Disc. | 1.1719 | 0.0006 | **0.0410** | 0.406 |
| GOOG | Communication | 1.1391 | 0.0005 | **0.0379** | 0.501 |
| JPM | Financials | 1.0961 | 0.0003 | 0.1761 | 0.523 |
| CAT | Industrials | 1.0721 | 0.0004 | 0.1338 | 0.410 |
| XOM | Energy | 0.8222 | -0.0000 | 0.9687 | 0.288 |
| AMT | Real Estate | 0.7004 | 0.0001 | 0.8335 | 0.243 |
| NEE | Utilities | 0.6415 | 0.0003 | 0.2958 | 0.217 |
| PG | Consumer Staples | 0.5124 | 0.0001 | 0.7914 | 0.246 |
| JNJ | Healthcare | 0.4927 | 0.0001 | 0.4781 | 0.235 |

Bold = significant at 5%.

### Pre- vs post-COVID beta (biggest changes)

| Stock | 2015-2019 | 2020-2025 | Change |
|---|---:|---:|---:|
| NEE | 0.3402 | 0.7453 | +0.4051 |
| AMT | 0.5984 | 0.7357 | +0.1373 |
| JNJ | 0.6896 | 0.4250 | -0.2646 |
| CAT | 1.3309 | 0.9830 | -0.3479 |
| AMZN | 1.3204 | 1.1212 | -0.1992 |

### Daily vs monthly beta (examples)

| Stock | Daily | Monthly | Diff |
|---|---:|---:|---:|
| AAPL | 1.2033 | 1.2071 | +0.004 |
| CAT | 1.0721 | 1.2733 | +0.201 |
| NEE | 0.6415 | 0.4534 | -0.188 |
| PG | 0.5124 | 0.4070 | -0.105 |

- The same 5 stocks have beta above 1 at both frequencies; the exact order shuffles a little.

## 5. Conclusions

**1. Which stocks have beta above or below 1?**
- **Above 1:** AAPL 1.20, AMZN 1.17, GOOG 1.14, JPM 1.10, CAT 1.07: tech, financials and industrials.
- **Below 1:** XOM 0.82, AMT 0.70, NEE 0.64, PG 0.51, JNJ 0.49: steady, inelastic demand.

**2. Are defensive stocks actually lower beta?**
- **Yes.** The lowest are JNJ 0.49, PG 0.51 and NEE 0.64 (healthcare, staples, utilities).
- Their revenue barely depends on the business cycle, as CAPM would predict.

**3. Which stocks have significant alpha?**
- **AAPL** (p = 0.048), **AMZN** (0.041) and **GOOG** (0.038), all growth stocks.
- Likely exposure to factors CAPM omits (size, value, momentum), not true mispricing.
- That points to multi-factor models such as Fama-French.

**4. Does beta change during crises?**
- **Yes.** Rolling betas spike in the COVID crash (March 2020).
- JNJ's beta sometimes turns negative (flight to safety).
- Pre vs post COVID:
  - NEE **more than doubled** (0.34 → 0.75);
  - JNJ fell (0.69 → 0.43).
- This breaks CAPM's constant-beta assumption.

**5. Are residuals normally distributed?**
- **No.** Jarque-Bera rejects normality for all 10 stocks.
- AAPL's kurtosis is **8.4** (normal = 3): extreme days are far more common than a normal model predicts.
- Volatility clusters in crises. Estimates stay unbiased, but standard errors are only approximate; Newey-West would fix that.

**6. Does daily vs monthly data change the conclusions?**
- **No.** The beta > 1 / beta < 1 split holds.
- Values do shift (CAT 1.07 → 1.27).
- R-squared is lower monthly for 8 of 10 stocks, with 131 monthly vs 2,764 daily observations.
- Frequency affects precision, not interpretation.

**Overall**
- CAPM produces sensible beta rankings and the right risk-return direction.
- Its failures (growth-stock alpha, unstable beta, fat tails) motivate:
  - Fama-French factors;
  - conditional CAPM;
  - robust (Newey-West) standard errors.
