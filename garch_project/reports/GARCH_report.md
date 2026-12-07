# GARCH Models for Global Equity Indices

Angelina Huang  
September 2026

---

## 1. Project description

- Compares four GARCH models on daily returns of four major equity indices.
- Questions: how volatility changes over time, how long shocks last, and whether the models give reliable **99% Value at Risk (VaR)** forecasts.

| Index | Ticker | Region |
|---|---|---|
| S&P 500 | `^GSPC` | United States |
| EURO STOXX 50 | `^STOXX50E` | Eurozone |
| Nikkei 225 | `^N225` | Japan |
| FTSE 100 | `^FTSE` | United Kingdom |

**Sample:** 2 April 2007 to 11 September 2026, about **4,800 observations** per index. The start date is when Yahoo Finance data for EURO STOXX 50 begins.

---

## 2. Theory

### Volatility clustering

- Large moves tend to follow large moves; calm periods tend to last.
- A constant-volatility model overstates risk in calm periods and understates it in crises.

### GARCH(1,1)

Today's variance depends on a constant, yesterday's squared shock and yesterday's variance:

$$\sigma_t^2 = \omega + \alpha \epsilon_{t-1}^2 + \beta \sigma_{t-1}^2$$

Expanding the recursion:

$$\sigma_t^2 = \frac{\omega}{1-\beta} + \alpha\sum_{i=1}^{\infty}\beta^{i-1}\epsilon_{t-i}^2$$

- This is an ARCH($\infty$) model: all past shocks matter, with shrinking weights.
- GARCH captures that whole history with three parameters.
- $\epsilon_t$ is the unexpected part of the return; $\sigma_t^2$ is conditional variance; volatility is its square root.
- $\omega$ is estimated from the data. It is not the long-run variance on its own.

| Parameter | Interpretation |
|---|---|
| $\alpha$ | Reaction to yesterday's shock |
| $\beta$ | Memory of yesterday's variance |
| $\alpha+\beta$ | Persistence; stationarity requires $< 1$ |
| $\ln(0.5)/\ln(\alpha+\beta)$ | Half-life of a variance shock, in trading days |
| $\omega/(1-\alpha-\beta)$ | Implied unconditional variance |

### Asymmetry

GJR-GARCH (Glosten, Jagannathan and Runkle, 1993) adds an indicator term:

$$\sigma_t^2 = \omega + \alpha\epsilon_{t-1}^2 + \gamma\epsilon_{t-1}^2\mathbb{1}_{\{\epsilon_{t-1}<0\}} + \beta\sigma_{t-1}^2$$

- Positive shock weight: $\alpha$. Negative shock weight: $\alpha+\gamma$.
- If $\gamma > 0$, a loss raises next-day variance more than a gain of the same size.
- This changes forecast volatility, not the predicted direction of returns.
- Persistence is $\alpha + \gamma/2 + \beta$ for symmetric shocks. Reported values use this; with skewed shocks it is an approximation.
- Possible causes: leverage (falling prices raise debt relative to equity) or investors demanding higher returns when risk rises. The model captures the pattern, not its cause.

### Distributional assumptions

- Normal GARCH already produces extreme returns, because volatility moves.
- To check whether that is enough, look at standardised residuals $\hat z_t = \hat\epsilon_t/\hat\sigma_t$ (shocks divided by their estimated volatility).
- **Student-$t$** allows more extreme shocks; $\nu$ controls tail thickness.
- **Skewed Student-$t$** adds $\lambda$, so the two tails can differ.

### Four-specification comparison

| Specification | Standardized shocks | Variance response |
|---|---|---|
| Normal GARCH | Normal, symmetric | Same for equal-sized gains and losses |
| Student-t GARCH | Symmetric, heavier tails | Same symmetric equation as normal GARCH |
| GJR-GARCH, Student-t shocks | Symmetric, heavier tails | Extra term for negative shocks |
| GJR-GARCH, skewed Student-t shocks | Heavy-tailed, unequal tails | Same GJR equation |

- Student-t here is a distribution, not a t-test.

![Standardized shock distributions and next-day volatility responses for the four GARCH specifications](../outputs/Four_GARCH_Specifications.png)

- Shocks have mean zero and variance one; the log density axis makes tail differences visible.
- The two Student-t models share a shock distribution. Models with the same variance equation share a response curve when parameters are fixed.
- These are illustrative curves, not fitted forecasts. They do not show which model is most accurate.
- Illustrative parameters: current daily volatility 1%; $\omega=0.000005$, $\alpha=0.05$, $\beta=0.85$, GJR $\gamma=0.10$, Student-t $\nu=6$, Hansen skewed-t $\lambda=-0.35$. Returns in decimals. Non-GJR models use $\gamma=0$.

---

## 3. Data

| Item | Source | Detail |
|---|---|---|
| Index prices | Yahoo Finance via `yfinance` | Daily close, `auto_adjust=True` |
| Returns | Computed | $100 \times \ln(P_t/P_{t-1})$ |

- **Log returns** add across time and suit the assumed distributions. They do not make the square-root-of-time rule exact when volatility changes.
- **Scaling by 100** gives percentage units. Unscaled daily variance is around $10^{-4}$, which makes fitting less stable.
- **Separate trading calendars.** Keeping only dates shared by all four markets would drop **6.5% to 9.5%** of observations.

---

## 4. Methodology

1. ARCH-LM and Ljung–Box tests: does volatility change over time?
2. Fit normal GARCH(1,1) by maximum likelihood.
3. Check standardised residuals; compare normal and Student-$t$ shocks.
4. Add GJR (different response to gains and losses) and skewed Student-$t$ (different tail shapes).
5. Compare fit with AIC and likelihood ratio tests. Lower AIC means a better fit-to-complexity balance.
6. Compare markets and repeat across sample periods.
7. Backtest 99% VaR on later data. Kupiec checks the breach rate; Christoffersen checks whether breaches cluster.

---

## 5. Results

### 5.1 Return patterns

| Index | Ann. vol (%) | Skewness | Excess kurtosis |
|---|---|---|---|
| SPX | 19.78 | −0.469 | 12.47 |
| SX5E | 21.78 | −0.304 | 7.71 |
| Nikkei | 23.95 | −0.444 | 8.21 |
| FTSE | 17.83 | −0.429 | 10.37 |

- **All four reject normality** (Jarque–Bera $p < 10^{-300}$).
- Negative skew: the left tail is longer. Positive excess kurtosis: more extreme days than a normal distribution.
- SPX has the highest excess kurtosis; FTSE has the lowest volatility.
- SPX's worst day is **−12.77%**, about ten times its daily standard deviation.

### 5.2 Specification tests

- **ARCH-LM rejects constant variance in all 16 tests** (4 indices × 4 lag choices).
- At 22 lags, the SPX regression has $R^2$ of **30%**: recent squared returns help explain today's.
- **Ljung–Box is 40 to 81 times larger on squared returns** than on returns: volatility is far more predictable than direction.
- Return autocorrelation is small ($|\bar\rho| \approx 0.04$), so the models use a constant mean.

### 5.3 Final model estimates

GJR-GARCH(1,1) with skewed Student-$t$ shocks. Persistence is how slowly a variance shock fades; half-life is the trading days for it to halve.

| Index | $\alpha$ | $\gamma$ | $\beta$ | Persistence | Half-life | $\nu$ | $\lambda$ |
|---|---|---|---|---|---|---|---|
| SPX | 0.000 | 0.250 | 0.859 | 0.9843 | 43.8 | 6.61 | −0.169 |
| SX5E | 0.000 | 0.226 | 0.869 | 0.9823 | 38.9 | 6.61 | −0.114 |
| Nikkei | 0.034 | 0.172 | 0.843 | 0.9623 | 18.0 | 7.78 | −0.088 |
| FTSE | 0.000 | 0.220 | 0.864 | 0.9743 | 26.6 | 7.12 | −0.126 |

### 5.4 Model comparison

AIC for all four specifications (lower is better):

| Index | Normal | $t$ | GJR-$t$ | GJR-skew$t$ |
|---|---|---|---|---|
| SPX | 13,380 | 13,098 | 12,923 | **12,852** |
| SX5E | 15,298 | 15,027 | 14,832 | **14,801** |
| Nikkei | 16,006 | 15,829 | 15,740 | **15,721** |
| FTSE | 13,034 | 12,800 | 12,661 | **12,620** |

- **GJR-skewt has the lowest AIC in every market.**
- Each added feature lowers AIC by **19 to 283**.
- All likelihood ratio statistics exceed the $\chi^2_1$ critical value of **6.63**. Parameter boundaries make some of these approximations less reliable.
- Biggest gain: heavy tails. Then asymmetric response to gains and losses. Then skewness.

### 5.5 Out-of-sample VaR

- Forecasts start January 2016 and use only earlier data.
- Models are refitted about once a year; a new one-day 99% VaR is produced each trading day.
- A breach is a loss larger than the VaR. A well-calibrated model breaches about **1%** of days.

| Specification | Mean violation rate | Kupiec failures | Christoffersen failures |
|---|---|---|---|
| Normal GARCH | 2.02% | 4 of 4 | 0 of 4 |
| $t$-GARCH | 1.31% | 2 of 4 | 1 of 4 |
| GJR-skew$t$ | 1.17% | 0 of 4 | 0 of 4 |

- **GJR-skewt is closest to 1% and passes every coverage and independence test.**
- This supports it for this sample; it does not prove it is always best.
- 1.17% is how often the threshold was crossed, not the size of the losses.
- Only three models were backtested. GJR with Student-$t$ shocks is in the AIC comparison but has no VaR result.

---

## 6. Conclusions

### Which index has the highest volatility?

- **Nikkei, at 23.9%**, then SX5E 21.8%, SPX 19.8%, FTSE 17.8%.
- The Nikkei stays relatively volatile in some calm global periods (2013 to 2016, and from 2024). Domestic monetary policy may explain this; this comparison does not prove it.

### Which index has the most persistent volatility?

- **SPX**, with a half-life of about **44 trading days** vs **18** for the Nikkei.
- **The difference is not statistically significant:** SPX vs Nikkei gives $t = 0.91$, $p \approx 0.36$, and the 95% confidence intervals overlap.
- The order is similar across specifications but changes in some sample periods.
- GJR persistence values rely on the symmetric-shock approximation above.
- Level and persistence are different things: the Nikkei swings more but recovers faster; SPX swings less but recovers more slowly.

### Do crisis periods show clear volatility spikes?

- **Yes.**
- 2008: annualised volatility stays around **40% to 60%** for roughly nine months.
- 2020: SPX peaks higher (about **97%** vs **85%** in 2008) but is back near 20% within months.
- 2011: SX5E rises to about **50%**; the Nikkei moves much less.

### Does Student-$t$ fit better than normal errors?

- **Yes, in this sample.** AIC falls by **177 to 283** vs normal GARCH.
- Normal GARCH breaches VaR at about twice the target rate and fails Kupiec in all four markets.
- The key evidence is not raw-return tails. It is that standardised residuals under normal GARCH still have excess kurtosis of **1.4 to 2.0**: extreme shocks remain after volatility is modelled.

### Are standardised residuals still autocorrelated?

- **Mostly no.** Ljung–Box on squared values drops from **2,770–6,824** (raw returns) to **19.8–30.7** (residuals).
- **11 of 12** tests find no significant remaining autocorrelation.
- The Nikkei keeps some dependence at short lags.
- SPX keeps mild autocorrelation in the residuals themselves: the constant mean misses some structure.
- These tests support the models but do not prove every assumption.

### How different are volatility dynamics across regions?

- All four markets show persistent volatility and a stronger response to losses.
- **SPX, SX5E, FTSE:** fitted $\alpha$ at or near zero. In the model, gains have almost no direct effect; losses add $\gamma$. This is a model estimate, not a claim that good news never matters.
- **Nikkei:** positive $\alpha$; losses move variance about **six times** as much as gains. Its $\lambda$ is closest to zero, so its shocks are the least skewed.

### Overall assessment

- Time-varying volatility is clearly supported.
- Heavy tails, asymmetric response and skewness each improve fit.
- Saved VaR results favour **GJR with skewed Student-$t$** among the three models tested.
- Findings apply to this sample. They do not establish a universally best model, and the archived backtest warnings still need checking.

---

## 7. Limitations

- **Backtest warnings need checking.** The saved notebook shows warnings when the VaR routine sets its starting variance. Check forecasts for valid values before treating results as independently verified. The example figure does not rerun the backtest.
- **No view of why a shock happened.** A brief trading disruption and a lasting crisis can produce similar shocks; GARCH uses only their size (and GJR their sign).
- **Parameters change over time.** Later periods show lower persistence and stronger responses to losses. One parameter set cannot fit every period.
- **Some estimates sit on a boundary.** $\hat\alpha = 0$ in three markets, so usual standard errors and tests are less reliable.
- **Simple mean equation.** A constant mean is assumed although small return autocorrelations remain.
- **Uncertain persistence rankings.** Intervals overlap and GJR persistence uses an approximation. Treat rankings as estimates, not established market differences.

---

## References

Black, F. (1976). Studies of stock price volatility changes.  
Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. *Journal of Econometrics*, 31(3).  
Christoffersen, P. (1998). Evaluating interval forecasts. *International Economic Review*, 39(4).  
Engle, R. (1982). Autoregressive conditional heteroscedasticity with estimates of the variance of United Kingdom inflation. *Econometrica*, 50(4).  
Engle, R. and Ng, V. (1993). Measuring and testing the impact of news on volatility. *Journal of Finance*, 48(5).  
Glosten, L., Jagannathan, R. and Runkle, D. (1993). On the relation between the expected value and the volatility of the nominal excess return on stocks. *Journal of Finance*, 48(5).  
Hansen, B. (1994). Autoregressive conditional density estimation. *International Economic Review*, 35(3).  
Kupiec, P. (1995). Techniques for verifying the accuracy of risk measurement models. *Journal of Derivatives*, 3(2).  
Nelson, D. (1991). Conditional heteroskedasticity in asset returns: a new approach. *Econometrica*, 59(2).

Implementation: [fitting code](../src/garch_models.py), [VaR code](../src/var_backtest.py), and [saved notebook](../notebooks/garch_analysis.ipynb). Distribution documentation: [arch volatility models](https://arch.readthedocs.io/en/stable/univariate/univariate_volatility_modeling.html) and [Hansen standardized skewed-t](https://arch.readthedocs.io/en/stable/univariate/generated/generated/arch.univariate.SkewStudent.loglikelihood.html).
