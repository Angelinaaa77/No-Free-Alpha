"""Correctness tests for the pairs trading engine.

The positive-control test matters for interpretation: if the engine earns money on a
synthetic pair that truly mean-reverts, then losses on real data reflect the market,
not a defect in the code.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from backtest import Config, decide_positions, run_backtest, simulate_pair  # noqa: E402
from metrics import summarize  # noqa: E402
from selection import Period, half_life, screen_period, engle_granger  # noqa: E402


def dates(n):
    return pd.bdate_range("2020-01-01", periods=n)


def ou_pair(n, seed, theta=0.15, sigma=0.01, beta=1.0):
    """log Y = beta * log X + OU noise, log X a random walk."""
    rng = np.random.default_rng(seed)
    log_x = np.log(50) + np.cumsum(rng.normal(0, 0.012, n))
    s = np.zeros(n)
    for t in range(1, n):
        s[t] = s[t - 1] - theta * s[t - 1] + rng.normal(0, sigma)
    log_y = 0.2 + beta * log_x + s
    return np.exp(log_y), np.exp(log_x)


# ---------------------------------------------------------------- state machine
def test_entry_and_mean_exit():
    z = np.array([0, 1.0, 2.1, 1.5, 0.4, -0.1, 0.0])
    pos, reasons = decide_positions(z, Config(entry=2.0, exit=0.0, stop=4.0))
    assert pos.tolist() == [0, 0, -1, -1, -1, 0, 0]
    assert reasons[5] == "mean"


def test_long_side_mirrors_short_side():
    z = -np.array([0, 1.0, 2.1, 1.5, 0.4, -0.1, 0.0])
    pos, _ = decide_positions(z, Config(entry=2.0, exit=0.0, stop=4.0))
    assert pos.tolist() == [0, 0, 1, 1, 1, 0, 0]


def test_stop_disarms_until_back_inside_entry_band():
    z = np.array([2.5, 4.2, 3.0, 2.5, 1.0, 2.5])
    pos, reasons = decide_positions(z, Config(entry=2.0, exit=0.0, stop=4.0))
    assert reasons[1] == "stop"
    assert pos.tolist() == [-1, 0, 0, 0, 0, -1]


def test_no_entry_beyond_stop():
    pos, _ = decide_positions(np.array([0.0, 4.5, 4.5]), Config(entry=2.0, stop=4.0))
    assert pos.tolist() == [0, 0, 0]


def test_max_hold_exit():
    z = np.full(6, 2.5)
    pos, reasons = decide_positions(z, Config(entry=2.0, stop=4.0, max_hold=3))
    assert reasons[3] == "max_hold"
    assert pos[3] == 0


# ---------------------------------------------------------------- execution & accounting
def test_execution_lag_and_forced_liquidation():
    n = 8
    py = np.full(n, 100.0); px = np.full(n, 100.0)
    py[2] = 100 * np.exp(0.25)  # z jumps on day 2 only
    daily, trades = simulate_pair(py, px, dates(n), beta=1.0, alpha=0.0, mu=0.0, sd=0.1,
                                  cfg=Config(entry=2.0, exit=0.0, lag=1))
    pos = daily["position"].tolist()
    assert pos[2] == 0 and pos[3] == -1      # decided at close 2, executed at close 3
    assert pos[-1] == 0                       # flat at period end


def test_cost_and_pnl_hand_calculation():
    n = 5
    d = dates(n)
    py = np.array([100.0, 100.0, 110.0, 105.0, 105.0])
    px = np.array([100.0, 100.0, 100.0, 100.0, 100.0])
    # z = log(py/px)/0.05 -> day 2 z ~ 1.9 (no entry), set sd so day 2 triggers short spread
    cfg = Config(entry=1.5, exit=0.5, stop=10, lag=0, cost_bps=10.0, borrow_rate=0.0)
    daily, trades = simulate_pair(py, px, d, beta=1.0, alpha=0.0, mu=0.0, sd=0.05, cfg=cfg)
    # Short spread opened at close of day 2: -0.5/110 units of Y, +0.5/100 units of X.
    # Day 3 P&L: -0.5/110 * (105 - 110) = 0.022727...; Day 4: zero (flat prices), forced exit.
    assert len(trades) == 1
    assert trades[0]["gross"] == pytest.approx(0.5 * 5 / 110)
    exit_notional = 0.5 / 110 * 105 + 0.5
    assert trades[0]["cost"] == pytest.approx(0.001 * (1.0 + exit_notional))
    assert daily["gross"].sum() == pytest.approx(trades[0]["gross"])


def test_borrow_accrues_on_short_leg_calendar_days():
    n = 4
    d = pd.DatetimeIndex(["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07"])  # Fri -> Mon gap
    py = np.array([100.0, 130.0, 130.0, 130.0]); px = np.full(n, 100.0)
    cfg = Config(entry=1.0, exit=-99, stop=99, lag=0, cost_bps=0.0, borrow_rate=0.365)
    daily, _ = simulate_pair(py, px, d, beta=1.0, alpha=0.0, mu=0.0, sd=0.1, cfg=cfg)
    # short 0.5 notional of Y from close of 2020-01-03; Monday accrues 3 calendar days
    assert daily["borrow"].iloc[2] == pytest.approx(0.365 * 0.5 * 3 / 365)


def test_no_lookahead_future_prices_do_not_change_past_positions():
    py, px = ou_pair(300, seed=1)
    cfg = Config(lag=1)
    base, _ = simulate_pair(py, px, dates(300), 1.0, 0.2, 0.0, 0.02, cfg)
    py2 = py.copy(); py2[200:] *= 1.5
    alt, _ = simulate_pair(py2, px, dates(300), 1.0, 0.2, 0.0, 0.02, cfg)
    assert base["position"].iloc[:200].equals(alt["position"].iloc[:200])


# ---------------------------------------------------------------- selection
def test_cointegration_test_separates_ou_from_independent_walks():
    py, px = ou_pair(252, seed=3)
    assert engle_granger(np.log(py), np.log(px))["pvalue"] < 0.01
    rng = np.random.default_rng(4)
    a = np.cumsum(rng.normal(0, 0.01, 252)); b = np.cumsum(rng.normal(0, 0.01, 252))
    assert engle_granger(a, b)["pvalue"] > 0.05


def test_half_life_matches_ou_speed():
    rng = np.random.default_rng(5)
    theta, s = 0.1, np.zeros(20_000)
    for t in range(1, len(s)):
        s[t] = (1 - theta) * s[t - 1] + rng.normal()
    assert half_life(s) == pytest.approx(np.log(2) / theta, rel=0.1)


# ---------------------------------------------------------------- positive control
def test_positive_control_engine_profits_on_true_mean_reversion():
    """Formation on one window, trade the next: a genuinely cointegrated pair must make money."""
    n_form, n_trade, n_pairs = 252, 504, 5
    cols, prices = [], {}
    for i in range(n_pairs):
        py, px = ou_pair(n_form + n_trade, seed=100 + i)
        prices[f"Y{i}"], prices[f"X{i}"] = py, px
        cols += [f"X{i}", f"Y{i}"]
    prices = pd.DataFrame(prices, index=dates(n_form + n_trade))
    groups = pd.Series({f"Y{i}": f"g{i}" for i in range(n_pairs)} | {f"X{i}": f"g{i}" for i in range(n_pairs)})
    period = Period("synthetic", 0, n_form, n_form + n_trade)
    screen = screen_period(np.log(prices), period, groups)
    cfg = Config(n_pairs=n_pairs, pvalue_max=0.05, cost_bps=5.0, borrow_rate=0.02)
    res = run_backtest(prices, screen, [period], cfg)
    stats = summarize(res.daily, res.trades)
    assert len(res.pairs) == n_pairs
    assert stats["total_return"] > 0.05
    assert stats["sharpe"] > 1.0
