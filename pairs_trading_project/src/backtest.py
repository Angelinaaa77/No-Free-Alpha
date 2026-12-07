"""Event-driven pairs backtest with execution lag, transaction costs and short borrow fees.

Conventions
-----------
* Spread  s_t = log(Y_t) - alpha - beta * log(X_t), estimated on the formation window only.
* z_t = (s_t - formation mean) / formation std. All parameters are frozen in the trading window.
* A decision made with the close of day t is executed at the close of day t + lag.
* "Long the spread" buys Y and sells X. Entry gross notional is 1 unit of the pair's capital
  slot, split as 1 / (1 + beta) in Y and beta / (1 + beta) in X. Share units are then held
  fixed until exit.
* Portfolio capital is split into `n_pairs` equal slots at the start of every trading period;
  slots without a selected pair hold cash earning zero.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from selection import Period, select_pairs


@dataclass(frozen=True)
class Config:
    pvalue_max: float = 0.05
    entry: float = 2.0
    exit: float = 0.0
    stop: float = 4.0            # use np.inf to disable
    max_hold: int = 10_000       # sessions; a large value effectively disables
    lookback: int = 252          # formation window, sessions
    n_pairs: int = 20
    cost_bps: float = 5.0        # per leg, per execution (commission + slippage)
    borrow_rate: float = 0.02    # annual, on short market value, calendar-day accrual
    lag: int = 1                 # execution delay in sessions

    def with_(self, **kw) -> "Config":
        return replace(self, **kw)


# --------------------------------------------------------------------------------------
# Signal state machine
# --------------------------------------------------------------------------------------
def decide_positions(z: np.ndarray, cfg: Config) -> tuple[np.ndarray, list[str | None]]:
    """Desired spread position after observing z_t (+1 long, -1 short, 0 flat) and exit reasons.

    Rules: enter when entry <= |z| < stop; exit at the mean band (|z| <= exit on the
    favourable side), at the stop, or after max_hold sessions. After a stop the pair is
    disarmed until |z| falls back below the entry threshold. No same-day re-entry.
    """
    n = len(z)
    desired = np.zeros(n, dtype=int)
    reasons: list[str | None] = [None] * n
    pos, held, armed = 0, 0, True
    for t in range(n):
        zt = z[t]
        exited = False
        if pos != 0:
            held += 1
            if (pos == 1 and zt <= -cfg.stop) or (pos == -1 and zt >= cfg.stop):
                reasons[t], pos, armed, exited = "stop", 0, False, True
            elif (pos == 1 and zt >= -cfg.exit) or (pos == -1 and zt <= cfg.exit):
                reasons[t], pos, exited = "mean", 0, True
            elif held >= cfg.max_hold:
                reasons[t], pos, exited = "max_hold", 0, True
        if not armed and abs(zt) < cfg.entry:
            armed = True
        if pos == 0 and not exited and armed and np.isfinite(zt):
            if cfg.entry <= zt < cfg.stop:
                pos, held = -1, 0
            elif -cfg.stop < zt <= -cfg.entry:
                pos, held = 1, 0
        desired[t] = pos
    return desired, reasons


# --------------------------------------------------------------------------------------
# Single pair, single trading period
# --------------------------------------------------------------------------------------
def simulate_pair(py: np.ndarray, px: np.ndarray, dates: pd.DatetimeIndex, beta: float,
                  alpha: float, mu: float, sd: float, cfg: Config) -> tuple[pd.DataFrame, list[dict]]:
    """Simulate one pair over one trading window. Returns daily P&L (slot-capital units) and trades."""
    n = len(py)
    z = (np.log(py) - alpha - beta * np.log(px) - mu) / sd
    desired, reasons = decide_positions(z, cfg)

    executed = np.zeros(n, dtype=int)
    if cfg.lag < n:
        executed[cfg.lag:] = desired[: n - cfg.lag]
    executed[-1] = 0  # liquidate at the final close of the trading period

    w_y, w_x = 1.0 / (1.0 + beta), beta / (1.0 + beta)
    c = cfg.cost_bps / 1e4
    gap_days = np.r_[0, np.diff(dates.values).astype("timedelta64[D]").astype(int)]

    gross = np.zeros(n); cost = np.zeros(n); borrow = np.zeros(n); notional = np.zeros(n)
    units_y = units_x = 0.0
    trades: list[dict] = []
    open_trade: dict | None = None
    for t in range(n):
        if t > 0 and (units_y or units_x):
            gross[t] = units_y * (py[t] - py[t - 1]) + units_x * (px[t] - px[t - 1])
            short_value = -min(units_y * py[t - 1], 0) - min(units_x * px[t - 1], 0)
            borrow[t] = cfg.borrow_rate * short_value * gap_days[t] / 365.0
            open_trade["gross"] += gross[t]; open_trade["borrow"] += borrow[t]
        prev = executed[t - 1] if t > 0 else 0
        if executed[t] != prev:
            if prev != 0:  # close
                traded = abs(units_y) * py[t] + abs(units_x) * px[t]
                cost[t] += c * traded; notional[t] += traded
                open_trade["cost"] += c * traded
                decision_day = t - cfg.lag
                open_trade.update(exit_date=dates[t], exit_z=z[t], sessions=t - open_trade["_t0"],
                                  exit_reason=(reasons[decision_day] if decision_day >= 0 and
                                               reasons[decision_day] else "period_end"))
                trades.append(open_trade); open_trade = None
                units_y = units_x = 0.0
            if executed[t] != 0:  # open
                d = executed[t]
                units_y, units_x = d * w_y / py[t], -d * w_x / px[t]
                cost[t] += c * 1.0; notional[t] += 1.0
                open_trade = {"entry_date": dates[t], "direction": int(d), "entry_z": z[t], "_t0": t,
                              "gross": 0.0, "cost": c * 1.0, "borrow": 0.0}
    daily = pd.DataFrame({"gross": gross, "cost": cost, "borrow": borrow, "notional": notional,
                          "z": z, "position": executed}, index=dates)
    for tr in trades:
        tr.pop("_t0")
        tr["net"] = tr["gross"] - tr["cost"] - tr["borrow"]
    return daily, trades


# --------------------------------------------------------------------------------------
# Portfolio
# --------------------------------------------------------------------------------------
@dataclass
class BacktestResult:
    daily: pd.DataFrame    # gross_ret, net_ret, cost, borrow, turnover, n_open
    trades: pd.DataFrame
    pairs: pd.DataFrame    # selected pairs per period


def run_backtest(prices: pd.DataFrame, screen: pd.DataFrame, periods: list[Period],
                 cfg: Config) -> BacktestResult:
    """Run the rolling portfolio. `screen` must come from the same lookback as `cfg.lookback`."""
    picked = select_pairs(screen, cfg.pvalue_max, cfg.n_pairs)
    by_period = {k: g for k, g in picked.groupby("period")}
    frames, all_trades = [], []
    for p in periods:
        window = prices.iloc[p.trade_start:p.trade_end].ffill()
        dates = window.index
        agg = pd.DataFrame(0.0, index=dates, columns=["gross", "cost", "borrow", "notional", "n_open"])
        for row in by_period.get(p.label, pd.DataFrame()).itertuples():
            daily, trades = simulate_pair(window[row.y].to_numpy(), window[row.x].to_numpy(), dates,
                                          row.beta, row.alpha, row.spread_mean, row.spread_std, cfg)
            agg[["gross", "cost", "borrow", "notional"]] += daily[["gross", "cost", "borrow", "notional"]].to_numpy()
            agg["n_open"] += (daily["position"].shift(1).fillna(0) != 0).astype(float)
            for tr in trades:
                tr.update(period=p.label, y=row.y, x=row.x, beta=row.beta)
            all_trades.extend(trades)
        # Slot P&L is in slot-capital units; convert to period-start capital and compound
        # within the period so that daily returns are relative to the previous day's equity.
        k = cfg.n_pairs
        net_pnl = (agg["gross"] - agg["cost"] - agg["borrow"]) / k
        net_eq = 1.0 + net_pnl.cumsum()
        gross_eq = 1.0 + (agg["gross"] / k).cumsum()
        prev_net = net_eq.shift(1).fillna(1.0)
        frames.append(pd.DataFrame({
            "gross_ret": gross_eq / gross_eq.shift(1).fillna(1.0) - 1.0,
            "net_ret": net_eq / prev_net - 1.0,
            "cost": agg["cost"] / k / prev_net,
            "borrow": agg["borrow"] / k / prev_net,
            "turnover": agg["notional"] / k / prev_net,
            "n_open": agg["n_open"],
            "period": p.label,
        }))
    daily = pd.concat(frames)
    trades = pd.DataFrame(all_trades)
    if not trades.empty:
        trades["return_on_notional"] = trades["net"]  # entry notional is 1 slot unit
    return BacktestResult(daily, trades, picked)
