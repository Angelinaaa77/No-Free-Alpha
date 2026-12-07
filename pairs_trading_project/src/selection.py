"""Pair formation: cointegration testing, hedge ratios, half-life and pair ranking."""
from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from statsmodels.tsa.stattools import adfuller, coint

COINT_MAXLAG = 5  # lag augmentation selected by AIC up to this order


@dataclass(frozen=True)
class Period:
    """One trading period with its formation window (index positions in the price frame)."""
    label: str           # e.g. "2015H1"
    form_start: int
    trade_start: int     # first trading day (inclusive)
    trade_end: int       # last trading day (exclusive)


def make_periods(index: pd.DatetimeIndex, lookback: int, first_year: int, last_year: int) -> list[Period]:
    """Calendar half-year trading periods, each preceded by `lookback` formation sessions."""
    periods = []
    for year in range(first_year, last_year + 1):
        for half, (m0, m1) in (("H1", (1, 6)), ("H2", (7, 12))):
            mask = (index.year == year) & (index.month >= m0) & (index.month <= m1)
            pos = np.flatnonzero(mask)
            if len(pos) == 0 or pos[0] < lookback:
                continue
            periods.append(Period(f"{year}{half}", pos[0] - lookback, pos[0], pos[-1] + 1))
    return periods


def half_life(spread: np.ndarray) -> float:
    """Ornstein-Uhlenbeck half-life from an AR(1) regression of spread changes on lagged level."""
    lag = spread[:-1]
    delta = np.diff(spread)
    slope = np.polyfit(lag, delta, 1)[0]
    return float(-np.log(2) / slope) if slope < 0 else np.inf


def engle_granger(log_y: np.ndarray, log_x: np.ndarray) -> dict:
    """Engle-Granger test of log_y on log_x with intercept, plus OLS hedge ratio and spread stats."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pvalue = coint(log_y, log_x, trend="c", maxlag=COINT_MAXLAG, autolag="aic")[1]
    beta, alpha = np.polyfit(log_x, log_y, 1)
    spread = log_y - alpha - beta * log_x
    return {
        "pvalue": float(pvalue),
        "beta": float(beta),
        "alpha": float(alpha),
        "spread_mean": float(spread.mean()),
        "spread_std": float(spread.std(ddof=1)),
        "half_life": half_life(spread),
        "return_corr": float(np.corrcoef(np.diff(log_y), np.diff(log_x))[0, 1]),
    }


def candidate_pairs(tickers: list[str], groups: pd.Series) -> list[tuple[str, str, str]]:
    """All same-sub-industry pairs among `tickers`, in alphabetical order (first ticker is y)."""
    present = groups.reindex(tickers).dropna()
    pairs = []
    for group, members in present.groupby(present).groups.items():
        for a, b in itertools.combinations(sorted(members), 2):
            pairs.append((a, b, group))
    return pairs


def screen_period(log_prices: pd.DataFrame, period: Period, groups: pd.Series) -> pd.DataFrame:
    """Test every eligible same-sub-industry pair over one formation window."""
    form = log_prices.iloc[period.form_start:period.trade_start]
    first_trade = log_prices.iloc[period.trade_start]
    eligible = [c for c in form.columns if form[c].notna().all() and pd.notna(first_trade[c])]
    rows = []
    for a, b, group in candidate_pairs(eligible, groups):
        stats = engle_granger(form[a].to_numpy(), form[b].to_numpy())
        rows.append({"period": period.label, "y": a, "x": b, "sub_industry": group, **stats})
    return pd.DataFrame(rows)


def screen_all(log_prices: pd.DataFrame, periods: list[Period], groups: pd.Series,
               n_jobs: int = -1) -> pd.DataFrame:
    frames = Parallel(n_jobs=n_jobs)(delayed(screen_period)(log_prices, p, groups) for p in periods)
    return pd.concat(frames, ignore_index=True)


def select_pairs(screen: pd.DataFrame, pvalue_max: float, n_pairs: int,
                 half_life_range: tuple[float, float] = (2.0, 40.0)) -> pd.DataFrame:
    """Per period: keep pairs passing the filters, rank by p-value, take the top `n_pairs`."""
    lo, hi = half_life_range
    ok = (screen["pvalue"] < pvalue_max) & screen["half_life"].between(lo, hi) & (screen["beta"] > 0)
    picked = screen[ok].sort_values(["period", "pvalue"]).groupby("period", sort=False).head(n_pairs)
    return picked.reset_index(drop=True)


def adf_pvalue(series: np.ndarray) -> float:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(adfuller(series, regression="c", autolag="AIC")[1])
