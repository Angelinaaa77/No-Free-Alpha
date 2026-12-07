"""Performance statistics. Annualization uses 252 sessions and includes flat days."""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def max_drawdown(returns: pd.Series) -> float:
    equity = (1 + returns).cumprod()
    return float((equity / equity.cummax() - 1).min())


def sharpe(returns: pd.Series) -> float:
    """Annualized Sharpe ratio with a zero cash benchmark."""
    sd = returns.std(ddof=1)
    return float(returns.mean() / sd * np.sqrt(TRADING_DAYS)) if sd > 0 else np.nan


def summarize(daily: pd.DataFrame, trades: pd.DataFrame, column: str = "net_ret") -> dict:
    r = daily[column]
    years = len(r) / TRADING_DAYS
    total = float((1 + r).prod() - 1)
    out = {
        "total_return": total,
        "annual_return": (1 + total) ** (1 / years) - 1 if years > 0 else np.nan,
        "annual_vol": float(r.std(ddof=1) * np.sqrt(TRADING_DAYS)),
        "sharpe": sharpe(r),
        "max_drawdown": max_drawdown(r),
        "annual_turnover": float(daily["turnover"].sum() / years) if years > 0 else np.nan,
        "annual_cost_drag": float((daily["cost"] + daily["borrow"]).sum() / years) if years > 0 else np.nan,
        "n_trades": int(len(trades)),
    }
    if len(trades):
        out.update(
            win_rate=float((trades["net"] > 0).mean()),
            avg_trade_return=float(trades["net"].mean()),
            avg_holding_sessions=float(trades["sessions"].mean()),
            stop_share=float((trades["exit_reason"] == "stop").mean()),
        )
    return out


def annual_table(daily: pd.DataFrame) -> pd.DataFrame:
    g = daily.groupby(daily.index.year)
    return pd.DataFrame({
        "gross_return": g["gross_ret"].apply(lambda x: (1 + x).prod() - 1),
        "net_return": g["net_ret"].apply(lambda x: (1 + x).prod() - 1),
        "cost_and_borrow": g.apply(lambda d: (d["cost"] + d["borrow"]).sum()),
        "net_sharpe": g["net_ret"].apply(sharpe),
    })


def rolling_sharpe(returns: pd.Series, window: int = 3 * TRADING_DAYS) -> pd.Series:
    return returns.rolling(window).mean() / returns.rolling(window).std() * np.sqrt(TRADING_DAYS)
