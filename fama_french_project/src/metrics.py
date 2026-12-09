"""Performance metrics for monthly return series."""
from __future__ import annotations

import numpy as np
import pandas as pd


def wealth(r: pd.Series) -> pd.Series:
    """Growth of $1."""
    return (1 + r.fillna(0)).cumprod()


def drawdown(r: pd.Series) -> pd.Series:
    w = wealth(r)
    return w / w.cummax() - 1


def max_drawdown(r: pd.Series) -> float:
    return drawdown(r).min()


def ann_return(r: pd.Series) -> float:
    """Geometric (compounded) annual return."""
    r = r.dropna()
    return (1 + r).prod() ** (12 / len(r)) - 1


def sharpe(r: pd.Series, rf: pd.Series | None = None) -> float:
    """Annualised Sharpe ratio. Long-short returns are already excess returns, so rf=None."""
    x = r.dropna() if rf is None else (r - rf).dropna()
    return np.sqrt(12) * x.mean() / x.std()


def perf_summary(r: pd.Series, rf: pd.Series | None = None, turnover: pd.Series | None = None) -> dict:
    """Headline statistics for one monthly return series."""
    r = r.dropna()
    out = {"ann_return": ann_return(r), "ann_vol": np.sqrt(12) * r.std(),
           "sharpe": sharpe(r, None if rf is None else rf.reindex(r.index)),
           "max_drawdown": max_drawdown(r), "hit_rate": (r > 0).mean(),
           "t_mean": r.mean() / (r.std() / np.sqrt(len(r))), "months": len(r)}
    if turnover is not None:
        out["turnover"] = turnover.reindex(r.index).mean()
    return out


def perf_table(returns: pd.DataFrame, rf: pd.Series | None = None) -> pd.DataFrame:
    return pd.DataFrame({c: perf_summary(returns[c], rf) for c in returns.columns}).T


def monthly_table(r: pd.Series) -> pd.DataFrame:
    """Year x month grid of returns, for the heatmap."""
    df = r.dropna().to_frame("r")
    df["year"], df["month"] = df.index.year, df.index.month
    return df.pivot(index="year", columns="month", values="r")
