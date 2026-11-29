# Four GARCH Specifications: Shock Distributions and Volatility Responses

Angelina Huang

This visual guide compares the four specifications fitted in the GARCH project. The curves use illustrative parameters to isolate the assumptions; they are not fitted forecasts or a ranking of forecasting accuracy.

![Standardized shock distributions and next-day volatility responses for the four GARCH specifications](Four_GARCH_Specifications.png)

[Interactive comparison](Four_GARCH_Specifications.html): download the HTML file and open it in a browser. An internet connection is required to load the chart components. GitHub displays the source rather than running the interactive page.

## What changes between the models?

| Specification | Standardized shocks | Variance response |
|---|---|---|
| Normal GARCH | Normal, symmetric | Equal response to equally sized positive and negative shocks |
| Student-t GARCH | Symmetric with heavier tails | Same symmetric variance equation as normal GARCH |
| GJR-GARCH with Student-t shocks | Symmetric with heavier tails | Separate contribution for negative shocks |
| GJR-GARCH with skewed Student-t shocks | Heavy-tailed, with unequal tail shapes | Same GJR variance equation |

Student-t is a probability distribution, not a t-test. GJR refers to Glosten, Jagannathan, and Runkle.

The distribution plot uses mean-zero, unit-variance shocks and a logarithmic density axis so tail differences remain visible. The Student-t distributions for the second and third models coincide. Holding variance parameters fixed, the response curves for the first two models coincide, as do those for the two GJR models.

## Variance equations

Standard GARCH(1,1):

$$\sigma_{t+1}^{2}=\omega+\alpha\epsilon_t^2+\beta\sigma_t^2.$$

GJR-GARCH:

$$\sigma_{t+1}^{2}=\omega+\alpha\epsilon_t^2+\gamma\epsilon_t^2\mathbf{1}(\epsilon_t<0)+\beta\sigma_t^2.$$

Here $\epsilon_t$ is the return shock relative to the conditional mean. Standard GARCH squares away its sign. GJR allows a separate negative-shock effect: the shock coefficient is $\alpha$ for a positive shock and $\alpha+\gamma$ for a negative one. The illustrated positive $\gamma$ makes negative shocks increase next-day variance more. Neither equation forecasts the sign of the next return.

Illustrative parameters: current daily volatility 1%; $\omega=0.000005$, $\alpha=0.05$, $\beta=0.85$, GJR $\gamma=0.10$, Student-t degrees of freedom $\nu=6$, and Hansen skewed-t shape $\lambda=-0.35$. Return units are decimals. Non-GJR models use $\gamma=0$.

## Relation to the saved project results

[The original report](GARCH_report.md#54-model-comparison) compares all four specifications by in-sample AIC. GJR-skewt has the lowest reported AIC for each index.

The saved out-of-sample VaR comparison contains **three specifications**: normal GARCH, Student-t GARCH, and GJR-skewt. It does not include a separate GJR-t VaR row. The original report gives mean violation rates of 2.02%, 1.31%, and 1.17%, respectively, against a 1% target. These are breach frequencies, not forecast loss thresholds. Its Christoffersen test is the independence test, separate from Kupiec coverage.

Those are archived results, not estimates recomputed for this guide. The saved notebook also contains warnings from variance initialization in the VaR routine; forecast finiteness and initialization need validation before treating the comparison as independently verified. Better AIC and non-rejection of VaR tests do not establish universal superiority or the smallest volatility forecasting error.

## Sources

- [Project fitting code](../src/garch_models.py), [VaR code](../src/var_backtest.py), and [saved notebook](../notebooks/garch_analysis.ipynb).
- [arch: GARCH, GJR-GARCH, and distribution assumptions](https://arch.readthedocs.io/en/stable/univariate/univariate_volatility_modeling.html).
- [arch: Hansen standardized skewed-t density](https://arch.readthedocs.io/en/stable/univariate/generated/generated/arch.univariate.SkewStudent.loglikelihood.html).
