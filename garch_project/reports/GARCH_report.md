# GARCH Models for Global Equity Indices

Angelina Huang  
September 2026

---

## 1. Project description

This project compares four GARCH models using daily returns from four major equity indices. It asks how volatility changes over time, how long shocks last, and whether the models give useful 99% Value at Risk (VaR) forecasts.

| Index | Ticker | Region |
|---|---|---|
| S&P 500 | `^GSPC` | United States |
| EURO STOXX 50 | `^STOXX50E` | Eurozone |
| Nikkei 225 | `^N225` | Japan |
| FTSE 100 | `^FTSE` | United Kingdom |

**Sample:** 2 April 2007 to 11 September 2026, with about 4,800 observations per index. All series start when Yahoo Finance data becomes available for EURO STOXX 50.

---

## 2. Theory

### Volatility clustering

Large market moves tend to follow other large moves. Calm periods also tend to last. This is called volatility clustering. A model with constant volatility can overstate risk in calm periods and understate it during crises.

### GARCH(1,1)

GARCH(1,1) estimates today's variance from a constant, yesterday's squared return shock, and yesterday's estimated variance:

$$\sigma_t^2 = \omega + \alpha \epsilon_{t-1}^2 + \beta \sigma_{t-1}^2$$

Expanding the same equation gives

$$\sigma_t^2 = \frac{\omega}{1-\beta} + \alpha\sum_{i=1}^{\infty}\beta^{i-1}\epsilon_{t-i}^2$$

This is an ARCH($\infty$) model: past squared shocks still matter, but their weights get smaller over time. GARCH captures this history with a small number of parameters.

Here $\epsilon_t$ is the unexpected part of the return, and $\sigma_t^2$ is conditional variance. Volatility is its square root. The constant $\omega$ is estimated from the data; it is not the long run variance by itself.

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

A positive shock has weight $\alpha$. A negative shock has weight $\alpha+\gamma$. If $\gamma$ is positive, a negative shock raises the next variance forecast more than a positive shock of the same size. This changes the forecast volatility, not the predicted direction of returns.

For symmetric shocks, persistence is $\alpha + \gamma/2 + \beta$. The reported persistence values use this convention. With skewed shocks, it is an approximation because the two sides need not contribute equally.

One possible explanation is leverage: a falling share price can raise a company's debt relative to its equity. Another is that rising risk leads investors to demand higher returns, which lowers prices. The model captures the pattern without proving its cause.

### Distributional assumptions

Even normal GARCH can produce extreme returns because volatility changes over time. To check whether that is enough, examine the standardised residuals $\hat z_t = \hat\epsilon_t/\hat\sigma_t$. These are return shocks divided by their estimated volatility.

Student-$t$ allows more extreme standardised shocks than a normal distribution. Its parameter $\nu$ controls tail thickness. Skewed Student-$t$ adds $\lambda$, which lets the two tails have different shapes.

### Four-specification comparison

| Specification | Standardized shocks | Variance response |
|---|---|---|
| Normal GARCH | Normal, symmetric | Equal response to equally sized positive and negative shocks |
| Student-t GARCH | Symmetric with heavier tails | Same symmetric variance equation as normal GARCH |
| GJR-GARCH with Student-t shocks | Symmetric with heavier tails | Separate contribution for negative shocks |
| GJR-GARCH with skewed Student-t shocks | Heavy-tailed, with unequal tail shapes | Same GJR variance equation |

Student-t is a distribution, not a t-test. GJR is named after Glosten, Jagannathan, and Runkle.

In the figure, shocks have mean zero and variance one. The logarithmic density axis makes differences in the tails easier to see. The two Student-t models share the same shock distribution. Models with the same variance equation also share a response curve when their parameters are held fixed.

![Standardized shock distributions and next-day volatility responses for the four GARCH specifications](../outputs/Four_GARCH_Specifications.png)

These example curves show how the assumptions differ. They are not fitted project forecasts and do not show which model is most accurate.

Illustrative parameters: current daily volatility 1%; $\omega=0.000005$, $\alpha=0.05$, $\beta=0.85$, GJR $\gamma=0.10$, Student-t degrees of freedom $\nu=6$, and Hansen skewed-t shape $\lambda=-0.35$. Return units are decimals. Non-GJR models use $\gamma=0$.

---

## 3. Data

| Item | Source | Detail |
|---|---|---|
| Index prices | Yahoo Finance via `yfinance` | Daily close, `auto_adjust=True` |
| Returns | Computed | $100 \times \ln(P_t/P_{t-1})$ |

**Log returns** add across time and work well with the assumed return distributions. They do not, by themselves, make the square root of time rule exact when volatility changes.

**Scaling by 100** expresses returns in percentage units and helps the numerical fitting routine. Without scaling, daily variance is around $10^{-4}$, which can make estimation less stable.

**Separate trading calendars.** Each index keeps its own trading days. Keeping only dates shared by all four markets would remove about 6.5% to 9.5% of observations.

---

## 4. Methodology

1. Use ARCH-LM and Ljung–Box tests to check whether volatility changes over time.
2. Fit normal GARCH(1,1) by maximum likelihood, which chooses parameters that make the observed data more likely.
3. Check the standardised residuals and compare normal and Student-$t$ shocks.
4. Add GJR to allow different responses to positive and negative shocks. Add skewed Student-$t$ to allow different tail shapes.
5. Compare model fit using AIC and likelihood ratio tests. Lower AIC means a better balance between fit and model complexity.
6. Compare markets and repeat the analysis across sample periods.
7. Test 99% VaR forecasts on later data. Kupiec checks the breach rate. Christoffersen checks whether breaches cluster.

---

## 5. Results

### 5.1 Return patterns

| Index | Ann. vol (%) | Skewness | Excess kurtosis |
|---|---|---|---|
| SPX | 19.78 | −0.469 | 12.47 |
| SX5E | 21.78 | −0.304 | 7.71 |
| Nikkei | 23.95 | −0.444 | 8.21 |
| FTSE | 17.83 | −0.429 | 10.37 |

All four return series reject normality (Jarque–Bera $p < 10^{-300}$). Negative skewness means the left tail is longer or more pronounced. Positive excess kurtosis means more extreme observations than a normal distribution would suggest.

SPX has the highest excess kurtosis, while FTSE has the lowest overall volatility. SPX's worst daily log return is −12.77%, about ten times its full sample daily standard deviation.

### 5.2 Specification tests

ARCH-LM finds changing variance in all sixteen tests, covering four indices and four lag choices. With twenty-two lags, the SPX regression has $R^2$ of 30%: recent squared returns help explain today's squared return.

Ljung–Box statistics are 40 to 81 times larger for squared returns than for returns. This suggests stronger dependence in volatility than in return direction. Average return autocorrelation is small ($|\bar\rho| \approx 0.04$), so the models use a constant mean.

### 5.3 Final model estimates

Estimates for GJR-GARCH(1,1) with skewed Student-$t$ shocks. Persistence measures how slowly a variance shock fades. Half-life is the number of trading days for its effect to fall by half:

| Index | $\alpha$ | $\gamma$ | $\beta$ | Persistence | Half-life | $\nu$ | $\lambda$ |
|---|---|---|---|---|---|---|---|
| SPX | 0.000 | 0.250 | 0.859 | 0.9843 | 43.8 | 6.61 | −0.169 |
| SX5E | 0.000 | 0.226 | 0.869 | 0.9823 | 38.9 | 6.61 | −0.114 |
| Nikkei | 0.034 | 0.172 | 0.843 | 0.9623 | 18.0 | 7.78 | −0.088 |
| FTSE | 0.000 | 0.220 | 0.864 | 0.9743 | 26.6 | 7.12 | −0.126 |

### 5.4 Model comparison

Lower AIC is better. All four specifications were fitted to each index:

| Index | Normal | $t$ | GJR-$t$ | GJR-skew$t$ |
|---|---|---|---|---|
| SPX | 13,380 | 13,098 | 12,923 | **12,852** |
| SX5E | 15,298 | 15,027 | 14,832 | **14,801** |
| Nikkei | 16,006 | 15,829 | 15,740 | **15,721** |
| FTSE | 13,034 | 12,800 | 12,661 | **12,620** |

Each added feature lowers AIC by 19 to 283. GJR with skewed Student-$t$ shocks has the lowest AIC in every market. Reported likelihood ratio statistics exceed the $\chi^2_1$ critical value of 6.63, although parameter boundaries make some standard test approximations less reliable.

The largest improvement comes from allowing heavy tails, followed by different responses to positive and negative shocks, then skewness.

### 5.5 Out-of-sample VaR

Starting in January 2016, each forecast uses only earlier data. Models are refitted about once a year and produce a new one day 99% VaR threshold each trading day. A breach occurs when the next loss exceeds that threshold. A well calibrated 99% VaR model should have a breach rate near 1%:

| Specification | Mean violation rate | Kupiec failures | Christoffersen failures |
|---|---|---|---|
| Normal GARCH | 2.02% | 4 of 4 | 0 of 4 |
| $t$-GARCH | 1.31% | 2 of 4 | 1 of 4 |
| GJR-skew$t$ | 1.17% | 0 of 4 | 0 of 4 |

The saved VaR comparison includes three models. GJR with Student-$t$ shocks appears in the AIC comparison but has no separate VaR result.

GJR with skewed Student-$t$ shocks has the closest mean breach rate to 1% and no rejections in the reported coverage or independence tests. This supports it for this sample. It does not prove that it always forecasts volatility best. A breach rate of 1.17% is how often a threshold was crossed, not the predicted loss size.

---

## 6. Conclusions

### Which index has the highest volatility?

The Nikkei has the highest annual volatility at 23.9%, followed by SX5E at 21.8%, SPX at 19.8%, and FTSE at 17.8%.

The Nikkei also stays relatively volatile during some calmer global periods, including 2013 to 2016 and from 2024. Domestic monetary policy may help explain this pattern, but this comparison does not establish the cause.

### Which index has the most persistent volatility?

SPX has the highest estimated persistence. Its reported variance half-life is about 44 trading days, compared with 18 for the Nikkei.

The difference is not statistically established. The SPX–Nikkei comparison gives $t = 0.91$, $p \approx 0.36$, and the 95% confidence intervals overlap. The order is similar across model specifications but changes in some sample periods. The reported GJR persistence values also use the symmetric shock approximation described above.

Volatility level and persistence measure different things. The Nikkei has larger swings but faster estimated recovery from shocks; SPX has smaller swings but slower estimated recovery.

### Do crisis periods show clear volatility spikes?

Yes. In 2008, annualised volatility stays around 40% to 60% for roughly nine months. In 2020, SPX reaches a higher peak of about 97%, compared with 85% in 2008, but returns near 20% within months. In 2011, SX5E rises to about 50%, while the Nikkei changes much less.

### Does Student-$t$ fit better than normal errors?

Yes, in this sample. Student-$t$ lowers AIC by 177 to 283 compared with normal GARCH. Normal GARCH also has about twice the target VaR breach rate and fails the Kupiec test in all four markets.

Heavy tails in raw returns alone do not justify Student-$t$. The stronger evidence is that standardised residuals still have excess kurtosis of 1.4 to 2.0 after fitting normal GARCH. Extreme shocks remain even after allowing volatility to change.

### Are standardised residuals still autocorrelated?

Most tests find little remaining dependence in squared standardised residuals. Before fitting, Ljung–Box statistics for squared returns range from 2,770 to 6,824. After fitting, they range from 19.8 to 30.7. Eleven of twelve reported tests find no significant remaining autocorrelation.

Some dependence remains in the Nikkei at shorter lags. SPX also retains mild autocorrelation in the residuals themselves, suggesting that its constant mean equation does not capture every pattern. These tests support the models without proving that every assumption is correct.

### How different are volatility dynamics across regions?

All four markets show persistent volatility and a stronger response to negative shocks.

The fitted $\alpha$ is at or near zero for SPX, SX5E, and FTSE. In these fitted models, the direct effect of a positive shock is very small, while negative shocks have an extra effect through $\gamma$. This is a model estimate, not a claim that good news never affects real market risk.

The Nikkei has a positive $\alpha$ and a response to negative shocks roughly six times its response to positive shocks. Its fitted $\lambda$ is also closest to zero, meaning less skewness in its standardised shock distribution.

### Overall assessment

The data support models that allow volatility to change over time. Heavy tails, different responses to gains and losses, and skewness improve the reported model fit. The saved VaR results also favour GJR with skewed Student-$t$ shocks among the three models tested.

These findings apply to this sample. They do not establish a universally best model, and the archived backtest warnings still need checking.

---

## 7. Limitations

**Backtest warnings need checking.** The saved notebook contains warnings when the VaR routine sets its starting variance. The forecasts should be checked for valid values before treating the saved results as independently verified. The example figure does not rerun the backtest.

**The model does not explain why a shock happened.** A brief trading disruption and a lasting financial crisis can produce similar return shocks. GARCH uses their size, and GJR also uses their sign, without knowing the underlying cause.

**Parameters can change over time.** Later sample periods show lower persistence and stronger responses to negative shocks. One set of parameters cannot describe every period equally well.

**Some estimates are at a parameter boundary.** $\hat\alpha = 0$ in three markets. Usual standard error and test approximations may be less reliable there.

**The mean equation is simple.** It assumes a constant mean even though small return autocorrelations remain.

**Persistence rankings are uncertain.** Confidence intervals overlap, and the reported GJR persistence uses a symmetric shock approximation. Treat the rankings as estimates, not established differences between markets.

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
