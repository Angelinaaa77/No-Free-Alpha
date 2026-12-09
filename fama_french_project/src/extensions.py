"""Research extensions to Stage 2.

1. Residual signals: rank stocks on returns the Fama-French factors cannot explain
   (residual momentum, Blitz-Huij-Martens 2011; idiosyncratic volatility, Ang et al. 2006).
2. Volatility management: scale a factor by the inverse of last month's realized variance
   (Moreira-Muir 2017), first on Ken French factors since 1963, then on our strategies.
3. Multiple testing: bootstrap confidence intervals, the Harvey-Liu-Zhu t > 3 hurdle and the
   Deflated Sharpe Ratio (Bailey-Lopez de Prado 2014) over every strategy tried.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

import backtest as bt
import metrics
import signals
import study
from data import load_daily_factors, load_prices

RESID_WINDOW = 36       # months of returns for the rolling FF3 regression
RESID_FACTORS = ["MKT", "SMB", "HML"]
MAX_LEVERAGE = 3.0      # cap on the volatility-managed scale (stock strategies)
HLZ_HURDLE = 3.0        # Harvey-Liu-Zhu (2016) t-stat hurdle for a new factor
EULER_GAMMA = 0.5772156649


# ---------- 1. residual signals ----------

def monthly_excess_returns(tickers: list[str], rf: pd.Series) -> pd.DataFrame:
    """Month-end excess returns; a month counts only if the stock traded in it."""
    adj = load_prices("adj_close")[tickers]
    me = adj.resample("ME").last().where(adj.notna().resample("ME").sum() > 0)
    ret = me.pct_change(fill_method=None)
    return ret.sub(rf.reindex(ret.index), axis=0)


def residual_signals(dates, tickers: list[str], ff: pd.DataFrame, window: int = RESID_WINDOW) -> pd.DataFrame:
    """Residual momentum and idiosyncratic volatility at each signal date.

    At month-end t each stock's last `window` excess returns (t-35..t) are regressed on FF3.
    - rmom: sum of residuals over t-11..t-1 divided by their std (same months as 12-1 momentum)
    - ivol: annualised std of all `window` residuals
    Only stocks with a complete return window get a value. Uses data up to t only.
    """
    R = monthly_excess_returns(tickers, ff["RF"])
    X = ff[RESID_FACTORS]
    rows = []
    for t in dates:
        win = R.loc[:t].iloc[-window:]
        if len(win) < window or win.index[-1] != t:
            continue
        ok = win.notna().all() & X.reindex(win.index).notna().all().all()
        Y = win.loc[:, ok].to_numpy()
        if Y.shape[1] == 0:
            continue
        Xc = np.column_stack([np.ones(window), X.reindex(win.index).to_numpy()])
        B = np.linalg.lstsq(Xc, Y, rcond=None)[0]
        E = Y - Xc @ B
        e = E[-12:-1]
        rows.append(pd.DataFrame({
            "date": t, "ticker": win.columns[ok],
            "rmom": e.sum(axis=0) / e.std(axis=0, ddof=1),
            "ivol": E.std(axis=0, ddof=Xc.shape[1]) * np.sqrt(12)}))
    return pd.concat(rows).set_index(["date", "ticker"])


def residual_scores(U: pd.DataFrame, scores: pd.DataFrame, ff: pd.DataFrame) -> pd.DataFrame:
    """Adds Residual momentum, Low idiosyncratic vol and Residual Defensive Quality to `scores`.

    Residual Defensive Quality is fixed in advance: Defensive Quality with total volatility
    replaced by idiosyncratic volatility.
    """
    tickers = U.index.get_level_values("ticker").unique().tolist()
    dates = U.index.get_level_values("date").unique()
    res = residual_signals(dates, tickers, ff)
    P = U.join(res)
    out = scores.copy()
    out["Residual momentum"] = signals.rank_score(P, "rmom", 1)
    out["Low idiosyncratic vol"] = signals.rank_score(P, "ivol", -1)
    return study.add_composite(out, "Residual Defensive Quality", ["Low idiosyncratic vol", "ROE", "Profitability"])


# ---------- 2. volatility management ----------

def realized_variance(daily: pd.Series) -> pd.Series:
    """Monthly realized variance: variance of daily returns x trading days, per calendar month."""
    g = daily.dropna().groupby(pd.Grouper(freq="ME"))
    return (g.var() * g.count()).dropna()


def managed_french(monthly: pd.DataFrame) -> pd.DataFrame:
    """Moreira-Muir volatility-managed Ken French factors.

    f_managed(t+1) = c / RV(t) x f(t+1), where RV(t) uses daily returns of month t only.
    c makes the managed factor's volatility equal to the original's. It only rescales, so
    Sharpe ratios and alpha t-stats do not depend on it.
    """
    daily = load_daily_factors()
    out = {}
    for f in ["MKT", "SMB", "HML", "RMW", "CMA", "MOM"]:
        rv = realized_variance(daily[f])
        rv.index = rv.index + pd.offsets.MonthEnd(1)        # known at t, applied to t+1
        raw = (monthly[f] / rv.reindex(monthly.index)).dropna()
        out[f] = raw * monthly[f].loc[raw.index].std() / raw.std()
    return pd.DataFrame(out)


def strategy_daily_returns(weights: pd.DataFrame, daily: pd.DataFrame) -> pd.Series:
    """Daily return of the portfolio held after each month-end rebalance (weights fixed in the month)."""
    held = weights.copy()
    held.index = held.index + pd.Timedelta(days=1)          # rebalanced at the month-end close
    daily = daily.loc[held.index[0]:]
    held = held.reindex(daily.index, method="ffill")
    cols = weights.columns
    return (held[cols] * daily[cols].fillna(0)).sum(axis=1)


def managed_weights(weights: pd.DataFrame, is_end: str = study.IS_END,
                    cap: float = MAX_LEVERAGE) -> tuple[pd.DataFrame, pd.Series]:
    """Scale each month's weights by c / RV of the strategy's own daily returns in the month just ended.

    c is set so the average scale over the in-sample years is 1 (no look-ahead), and the
    scale is capped at `cap`. Costs of changing the scale are charged by bt.run.
    """
    tickers = weights.columns.tolist()
    daily = load_prices("adj_close")[tickers].pct_change(fill_method=None)
    rv = realized_variance(strategy_daily_returns(weights, daily))
    inv = (1 / rv).reindex(weights.index)
    c = 1 / inv.loc[:is_end].mean()
    scale = (c * inv).clip(upper=cap).fillna(1.0)
    return weights.mul(scale, axis=0), scale


def run_managed(score: pd.Series, U: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Beta-neutral long-short as in study.run_factor, then volatility-managed."""
    w = bt.beta_neutral(bt.long_short_weights(score), U["beta"])
    wm, scale = managed_weights(w)
    return bt.run(wm, U["ret_next"]), scale


def managed_alpha(managed: pd.Series, original: pd.Series, hac_lags: int = 6) -> dict:
    """Moreira-Muir test: regress the managed factor on the original. Alpha > 0 = timing adds value."""
    import statsmodels.api as sm
    df = pd.concat([managed.rename("y"), original.rename("x")], axis=1).dropna()
    res = sm.OLS(df["y"], sm.add_constant(df["x"])).fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags})
    return {"alpha_ann": 12 * res.params["const"], "alpha_t": res.tvalues["const"], "beta": res.params["x"],
            "r2": res.rsquared}


# ---------- 3. multiple testing ----------

def bootstrap_sharpe(r: pd.Series, n_boot: int = 10_000, block: int = 6, seed: int = 0) -> dict:
    """Circular block bootstrap of the annualised Sharpe ratio (blocks keep autocorrelation)."""
    x = r.dropna().to_numpy()
    T = len(x)
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(T / block))
    idx = (rng.integers(0, T, (n_boot, nb))[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :T] % T
    s = x[idx]
    sr = np.sqrt(12) * s.mean(axis=1) / s.std(axis=1, ddof=1)
    lo, hi = np.percentile(sr, [2.5, 97.5])
    return {"ci_low": lo, "ci_high": hi, "p_sharpe_le_0": (sr <= 0).mean()}


def probabilistic_sharpe(r: pd.Series, sr0: float = 0.0) -> float:
    """P(true Sharpe > sr0), adjusting for sample length, skewness and fat tails. Monthly units."""
    r = r.dropna()
    sr = r.mean() / r.std()
    skew, kurt = stats.skew(r), stats.kurtosis(r, fisher=False)
    z = (sr - sr0) * np.sqrt(len(r) - 1) / np.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr ** 2)
    return float(stats.norm.cdf(z))


def effective_trials(trials: pd.DataFrame) -> float:
    """Number of independent trials implied by the average pairwise correlation."""
    c = trials.corr().to_numpy()
    rho = np.clip(c[np.triu_indices_from(c, k=1)].mean(), 0, 1)
    return rho + (1 - rho) * trials.shape[1]


def expected_max_sharpe(trial_sharpes: pd.Series, n: float) -> float:
    """Expected best Sharpe (monthly) among n trials whose true Sharpe is zero."""
    s = trial_sharpes.std(ddof=1)
    return s * ((1 - EULER_GAMMA) * stats.norm.ppf(1 - 1 / n) + EULER_GAMMA * stats.norm.ppf(1 - 1 / (n * np.e)))


def all_trials(U: pd.DataFrame, extra: dict[str, pd.Series]) -> pd.DataFrame:
    """Net monthly returns of every strategy tried in the study.

    11 scores x 4 constructions (the construction grid) plus the extra strategies tested later.
    """
    out = {}
    for name, sector, beta in [("plain", False, False), ("sector-neutral", True, False),
                               ("beta-neutral", False, True), ("sector + beta-neutral", True, True)]:
        S = signals.all_scores(U, by_sector=sector)
        for c in S.columns:
            out[f"{c} | {name}"] = study.run_factor(S[c], U, beta_neutral=beta)["net"]
    out.update(extra)
    return pd.DataFrame(out)


def deflated_sharpe(r: pd.Series, trials: pd.DataFrame) -> dict:
    """Deflated Sharpe Ratio of `r` given every strategy tried over the same months.

    The bar is the best Sharpe expected by luck alone among that many zero-skill trials,
    using both the raw count and the correlation-adjusted (effective) count.
    """
    r = r.dropna()
    T = trials.reindex(r.index)
    trial_sr = T.mean() / T.std()
    n_raw, n_eff = T.shape[1], effective_trials(T)
    sr0_raw, sr0_eff = expected_max_sharpe(trial_sr, n_raw), expected_max_sharpe(trial_sr, n_eff)
    return {"trials": n_raw, "effective_trials": n_eff,
            "luck_bar (all)": np.sqrt(12) * sr0_raw, "luck_bar (effective)": np.sqrt(12) * sr0_eff,
            "DSR, all trials": probabilistic_sharpe(r, sr0_raw),
            "DSR, effective trials": probabilistic_sharpe(r, sr0_eff)}


def significance_table(strategies: dict[str, pd.Series], trials: pd.DataFrame) -> pd.DataFrame:
    """Bootstrap CI, t-stat vs the t > 3 hurdle, PSR and Deflated Sharpe for each strategy."""
    rows = {}
    for name, r in strategies.items():
        r = r.dropna()
        d = deflated_sharpe(r, trials)
        rows[name] = {"sharpe": metrics.sharpe(r), **bootstrap_sharpe(r),
                      "t_stat": r.mean() / r.std() * np.sqrt(len(r)),
                      "PSR (SR > 0)": probabilistic_sharpe(r),
                      "DSR, all trials": d["DSR, all trials"], "DSR, effective trials": d["DSR, effective trials"]}
    return pd.DataFrame(rows).T
