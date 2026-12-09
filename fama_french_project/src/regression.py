"""Stage 1: factor model regressions, GRS test, rolling exposures, factor replication."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.regression.rolling import RollingOLS

MODELS = {
    "CAPM": ["MKT"],
    "FF3": ["MKT", "SMB", "HML"],
    "Carhart": ["MKT", "SMB", "HML", "MOM"],
    "FF5": ["MKT", "SMB", "HML", "RMW", "CMA"],
    "FF5+MOM": ["MKT", "SMB", "HML", "RMW", "CMA", "MOM"],
}
HAC_LAGS = 6  # Newey-West lags for monthly data


def fit(y: pd.Series, factors: pd.DataFrame, cols: list[str], hac_lags: int = HAC_LAGS):
    """OLS of excess returns on factors, with Newey-West (HAC) standard errors."""
    df = pd.concat([y.rename("y"), factors[cols]], axis=1).dropna()
    X = sm.add_constant(df[cols])
    return sm.OLS(df["y"], X).fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags})


def regression_table(excess: pd.DataFrame, factors: pd.DataFrame,
                     models: dict[str, list[str]] = MODELS) -> pd.DataFrame:
    """One row per (asset, model): monthly alpha, its t-stat and p-value, betas, R-squared."""
    rows = []
    for asset in excess.columns:
        for name, cols in models.items():
            r = fit(excess[asset], factors, cols)
            row = {"asset": asset, "model": name, "n": int(r.nobs),
                   "alpha": r.params["const"], "alpha_t": r.tvalues["const"],
                   "alpha_p": r.pvalues["const"], "r2": r.rsquared, "adj_r2": r.rsquared_adj,
                   "resid_vol": np.sqrt(r.mse_resid)}
            for c in cols:
                row[f"b_{c}"] = r.params[c]
                row[f"t_{c}"] = r.tvalues[c]
            rows.append(row)
    return pd.DataFrame(rows)


def grs_test(excess: pd.DataFrame, factors: pd.DataFrame, cols: list[str]) -> dict:
    """Gibbons-Ross-Shanken test that all N alphas are jointly zero.

    GRS = (T-N-K)/N * a' S^-1 a / (1 + mu' O^-1 mu) ~ F(N, T-N-K),
    with S the residual covariance and O the factor covariance (MLE).
    """
    df = pd.concat([excess, factors[cols]], axis=1).dropna()
    R, F = df[excess.columns].to_numpy(), df[cols].to_numpy()
    T, N, K = len(df), R.shape[1], F.shape[1]
    X = np.column_stack([np.ones(T), F])
    B, *_ = np.linalg.lstsq(X, R, rcond=None)
    alpha, resid = B[0], R - X @ B
    sigma = resid.T @ resid / T
    mu = F.mean(axis=0)
    omega = np.cov(F, rowvar=False, bias=True).reshape(K, K)
    grs = (T - N - K) / N * (alpha @ np.linalg.solve(sigma, alpha)) / (1 + mu @ np.linalg.solve(omega, mu))
    return {"GRS": grs, "p_value": stats.f.sf(grs, N, T - N - K),
            "mean_abs_alpha": np.abs(alpha).mean(), "T": T, "N": N}


def grs_table(excess: pd.DataFrame, factors: pd.DataFrame,
              models: dict[str, list[str]] = MODELS) -> pd.DataFrame:
    return pd.DataFrame({m: grs_test(excess, factors, c) for m, c in models.items()}).T


def rolling_betas(y: pd.Series, factors: pd.DataFrame, cols: list[str], window: int = 60) -> pd.DataFrame:
    """Rolling-window OLS coefficients (alpha in 'const')."""
    df = pd.concat([y.rename("y"), factors[cols]], axis=1).dropna()
    res = RollingOLS(df["y"], sm.add_constant(df[cols]), window=window).fit()
    return res.params.dropna()


def risk_decomposition(y: pd.Series, factors: pd.DataFrame, cols: list[str]) -> pd.Series:
    """Share of return variance from each factor (Euler split) plus the residual.

    share_k = b_k * Cov(f_k, b'f) / Var(y); shares sum to 1 with the residual.
    """
    r = fit(y, factors, cols)
    df = pd.concat([y.rename("y"), factors[cols]], axis=1).dropna()
    b = r.params[cols]
    systematic = df[cols] @ b
    var_y = df["y"].var()
    shares = {c: b[c] * df[c].cov(systematic) / var_y for c in cols}
    shares["residual"] = r.resid.var() / var_y
    return pd.Series(shares)


def oos_r2(y: pd.Series, factors: pd.DataFrame, cols: list[str], window: int = 60) -> float:
    """Out-of-sample R^2 of factor betas.

    Betas are estimated on the past `window` months only, then multiplied by next month's
    realised factor returns (no alpha). R^2 = 1 - SSE / sum(y^2), a zero-return benchmark.
    """
    df = pd.concat([y.rename("y"), factors[cols]], axis=1).dropna()
    betas = RollingOLS(df["y"], df[cols], window=window).fit().params.shift(1)
    pred = (betas * df[cols]).sum(axis=1, min_count=len(cols))
    ok = pred.notna()
    err = df.loc[ok, "y"] - pred[ok]
    return 1 - (err ** 2).sum() / (df.loc[ok, "y"] ** 2).sum()


def residual_diagnostics(y: pd.Series, factors: pd.DataFrame, cols: list[str]) -> dict:
    """Normality, autocorrelation and heteroskedasticity checks on OLS residuals."""
    from statsmodels.stats.diagnostic import acorr_ljungbox, het_breuschpagan
    from statsmodels.stats.stattools import durbin_watson, jarque_bera

    df = pd.concat([y.rename("y"), factors[cols]], axis=1).dropna()
    X = sm.add_constant(df[cols])
    resid = sm.OLS(df["y"], X).fit().resid
    jb_p = jarque_bera(resid)[1]
    lb_p = acorr_ljungbox(resid, lags=[12])["lb_pvalue"].iloc[0]
    bp_p = het_breuschpagan(resid, X)[1]
    return {"durbin_watson": durbin_watson(resid), "jarque_bera_p": jb_p,
            "ljung_box12_p": lb_p, "breusch_pagan_p": bp_p,
            "skew": stats.skew(resid), "excess_kurtosis": stats.kurtosis(resid)}


def replicate_smb_hml(six: pd.DataFrame) -> pd.DataFrame:
    """Build SMB and HML from the 6 size x book-to-market portfolios (Fama-French 1993).

    SMB = average of 3 small portfolios - average of 3 big portfolios
    HML = average of 2 value portfolios - average of 2 growth portfolios
    """
    small = six[["SMALL LoBM", "ME1 BM2", "SMALL HiBM"]].mean(axis=1)
    big = six[["BIG LoBM", "ME2 BM2", "BIG HiBM"]].mean(axis=1)
    value = six[["SMALL HiBM", "BIG HiBM"]].mean(axis=1)
    growth = six[["SMALL LoBM", "BIG LoBM"]].mean(axis=1)
    return pd.DataFrame({"SMB": small - big, "HML": value - growth})


def factor_summary(factors: pd.DataFrame) -> pd.DataFrame:
    """Annualised mean, volatility, Sharpe, t-stat of the mean, max drawdown per factor."""
    from metrics import max_drawdown

    out = {}
    for c in factors.columns:
        x = factors[c].dropna()
        out[c] = {"ann_mean": 12 * x.mean(), "ann_vol": np.sqrt(12) * x.std(),
                  "sharpe": np.sqrt(12) * x.mean() / x.std(),
                  "t_mean": x.mean() / (x.std() / np.sqrt(len(x))),
                  "max_drawdown": max_drawdown(x), "months": len(x)}
    return pd.DataFrame(out).T
