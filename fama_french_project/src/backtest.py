"""Stage 2: quintile sorts and long-short backtests with turnover and transaction costs."""
from __future__ import annotations

import numpy as np
import pandas as pd

import statsmodels.api as sm

N_GROUPS = 5
COST_BPS = 10  # cost per dollar traded, one way (large-cap US equities)


def _wide(s: pd.Series) -> pd.DataFrame:
    return s.unstack("ticker")


def quantile_returns(score: pd.Series, ret_next: pd.Series, n: int = N_GROUPS) -> pd.DataFrame:
    """Equal-weighted next-month return of each score quintile (Q1 = worst, Q5 = best).

    Indexed by the month the return is earned (t+1).
    """
    df = pd.DataFrame({"score": score, "r": ret_next}).dropna(subset=["score"])
    df["r"] = df["r"].fillna(0.0)  # no return next month (rare): assume flat
    df["q"] = df.groupby(level="date")["score"].transform(
        lambda x: pd.qcut(x.rank(method="first"), n, labels=False) + 1)
    out = df.groupby([df.index.get_level_values("date"), "q"])["r"].mean().unstack("q")
    out.columns = [f"Q{c}" for c in out.columns]
    out.index = out.index + pd.offsets.MonthEnd(1)
    return out


def long_short_weights(score: pd.Series, n: int = N_GROUPS, mcap: pd.Series | None = None) -> pd.DataFrame:
    """Weights at each rebalance date: long the top group (+1), short the bottom group (-1).

    Equal weights by default; value weights if `mcap` is given.
    """
    df = pd.DataFrame({"score": score}).dropna()
    df["pct"] = df.groupby(level="date")["score"].rank(pct=True)
    long, short = df["pct"] > 1 - 1 / n, df["pct"] <= 1 / n
    size = pd.Series(1.0, index=df.index) if mcap is None else mcap.reindex(df.index).fillna(0)
    lw = (size * long) / (size * long).groupby(level="date").transform("sum")
    sw = (size * short) / (size * short).groupby(level="date").transform("sum")
    return _wide(lw - sw).fillna(0.0)


def beta_neutral(weights: pd.DataFrame, beta: pd.Series, clip=(0.3, 3.0)) -> pd.DataFrame:
    """Scale each leg so the portfolio has zero market beta (Frazzini-Pedersen style).

    The long leg is scaled by 1/beta_long and the short leg by 1/beta_short, using each
    stock's trailing 1-year beta. A low-volatility long-short is otherwise short the market.
    """
    B = _wide(beta.clip(*clip)).reindex_like(weights)
    long, short = weights.clip(lower=0), -weights.clip(upper=0)
    bl = (long * B).sum(axis=1).replace(0, np.nan)
    bs = (short * B).sum(axis=1).replace(0, np.nan)
    return (long.div(bl, axis=0) - short.div(bs, axis=0)).fillna(0.0)


def run(weights: pd.DataFrame, ret_next: pd.Series, cost_bps: float = COST_BPS) -> pd.DataFrame:
    """Monthly backtest of a weight matrix.

    - gross: sum of weight x next-month return
    - turnover: one-way share of the book traded = sum|w_new - w_drifted| / (2 x gross)
      (a full rebalance of both legs = 100%)
    - net: gross minus cost_bps on every dollar traded
    Returns are indexed by the month they are earned (t+1).
    """
    R = _wide(ret_next).reindex(index=weights.index, columns=weights.columns).fillna(0.0)
    gross = (weights * R).sum(axis=1)

    # weights drift with returns during the month; each leg keeps its gross size
    grown = weights * (1 + R)
    long_part, short_part = grown.clip(lower=0), grown.clip(upper=0)
    long_gross, short_gross = weights.clip(lower=0).sum(axis=1), -weights.clip(upper=0).sum(axis=1)
    drifted = (long_part.div(long_part.sum(axis=1).replace(0, np.nan), axis=0).mul(long_gross, axis=0).fillna(0)
               + short_part.div(-short_part.sum(axis=1).replace(0, np.nan), axis=0).mul(short_gross, axis=0).fillna(0))
    traded = (weights - drifted.shift(1)).abs().sum(axis=1)
    traded.iloc[0] = weights.iloc[0].abs().sum()  # initial build
    cost = traded * cost_bps / 1e4
    book = weights.abs().sum(axis=1).replace(0, np.nan)

    out = pd.DataFrame({"gross": gross, "cost": cost, "net": gross - cost, "turnover": traded / (2 * book),
                        "n_long": (weights > 0).sum(axis=1), "n_short": (weights < 0).sum(axis=1)})
    out.index = out.index + pd.offsets.MonthEnd(1)
    return out


def long_only_weights(score: pd.Series, n: int = N_GROUPS) -> pd.DataFrame:
    """Equal weights in the top group only (fully invested, no shorting)."""
    df = pd.DataFrame({"score": score}).dropna()
    top = df.groupby(level="date")["score"].rank(pct=True) > 1 - 1 / n
    w = top / top.groupby(level="date").transform("sum")
    return _wide(w.astype(float)).fillna(0.0)


def run_long_only(weights: pd.DataFrame, ret_next: pd.Series, cost_bps: float = COST_BPS) -> pd.DataFrame:
    R = _wide(ret_next).reindex(index=weights.index, columns=weights.columns).fillna(0.0)
    gross = (weights * R).sum(axis=1)
    grown = weights * (1 + R)
    drifted = grown.div(grown.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    traded = (weights - drifted.shift(1)).abs().sum(axis=1)
    traded.iloc[0] = 1.0
    cost = traded * cost_bps / 1e4
    out = pd.DataFrame({"gross": gross, "cost": cost, "net": gross - cost, "turnover": traded / 2})
    out.index = out.index + pd.offsets.MonthEnd(1)
    return out


def spanning_regression(r: pd.Series, factors: pd.DataFrame,
                        cols=("MKT", "SMB", "HML", "RMW", "CMA", "MOM"), hac_lags: int = 6) -> dict:
    """Regress a long-short return on known factors.

    Alpha = return the known factors cannot explain. A factor that is 'just repackaged'
    value, momentum or size has a high R^2 and an alpha near zero.
    """
    cols = list(cols)
    df = pd.concat([r.rename("y"), factors[cols]], axis=1).dropna()
    res = sm.OLS(df["y"], sm.add_constant(df[cols])).fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags})
    out = {"alpha_ann": 12 * res.params["const"], "alpha_t": res.tvalues["const"],
           "alpha_p": res.pvalues["const"], "r2": res.rsquared, "months": int(res.nobs)}
    out.update({f"b_{c}": res.params[c] for c in cols})
    out.update({f"t_{c}": res.tvalues[c] for c in cols})
    return out
