"""Checks for regressions, metrics, the backtest engine and the split adjustment."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import backtest  # noqa: E402
import metrics  # noqa: E402
import regression as rg  # noqa: E402
from signals import split_factor_after  # noqa: E402

rng = np.random.default_rng(0)
DATES = pd.date_range("2000-01-31", periods=240, freq="ME")


def _factors():
    f = pd.DataFrame(rng.normal(0.005, 0.04, (240, 3)), index=DATES, columns=["MKT", "SMB", "HML"])
    f["RF"] = 0.001
    return f


def test_ols_recovers_known_betas():
    f = _factors()
    y = 0.002 + 1.2 * f.MKT - 0.4 * f.SMB + 0.7 * f.HML + rng.normal(0, 0.001, 240)
    r = rg.fit(y, f, ["MKT", "SMB", "HML"])
    assert r.params["MKT"] == pytest.approx(1.2, abs=0.01)
    assert r.params["HML"] == pytest.approx(0.7, abs=0.01)
    assert r.params["const"] == pytest.approx(0.002, abs=0.0005)


def test_grs_does_not_reject_when_alphas_are_zero():
    f = _factors()
    excess = pd.DataFrame({f"p{i}": rng.uniform(0.5, 1.5) * f.MKT + rng.normal(0, 0.02, 240)
                           for i in range(10)})
    out = rg.grs_test(excess, f, ["MKT"])
    assert out["p_value"] > 0.01


def test_grs_rejects_large_alphas():
    f = _factors()
    excess = pd.DataFrame({f"p{i}": 0.01 + f.MKT + rng.normal(0, 0.01, 240) for i in range(10)})
    assert rg.grs_test(excess, f, ["MKT"])["p_value"] < 1e-6


def test_risk_decomposition_sums_to_one():
    f = _factors()
    y = f.MKT + 0.5 * f.HML + rng.normal(0, 0.02, 240)
    shares = rg.risk_decomposition(y, f, ["MKT", "SMB", "HML"])
    assert shares.sum() == pytest.approx(1.0, abs=1e-6)


def test_replicate_smb_hml_formula():
    six = pd.DataFrame([[0.03, 0.02, 0.05, 0.01, 0.00, 0.02]],
                       columns=["SMALL LoBM", "ME1 BM2", "SMALL HiBM", "BIG LoBM", "ME2 BM2", "BIG HiBM"])
    rep = rg.replicate_smb_hml(six)
    assert rep["SMB"].iloc[0] == pytest.approx(0.10 / 3 - 0.03 / 3)
    assert rep["HML"].iloc[0] == pytest.approx((0.05 + 0.02) / 2 - (0.03 + 0.01) / 2)


def test_max_drawdown():
    r = pd.Series([0.10, -0.50, 0.20, 0.10])
    assert metrics.max_drawdown(r) == pytest.approx(-0.5)


def _panel(scores, rets):
    idx = pd.MultiIndex.from_product([DATES[:3], list("ABCDEFGHIJ")], names=["date", "ticker"])
    return pd.Series(scores, index=idx), pd.Series(rets, index=idx)


def test_long_short_weights_sum_to_plus_and_minus_one():
    score, _ = _panel(np.tile(np.arange(10), 3), 0.0)
    w = backtest.long_short_weights(score)
    assert np.allclose(w.clip(lower=0).sum(axis=1), 1)
    assert np.allclose(w.clip(upper=0).sum(axis=1), -1)
    assert list(w.columns[w.iloc[0] > 0]) == ["I", "J"]


def test_turnover_zero_when_ranks_and_returns_do_not_change():
    score, ret = _panel(np.tile(np.arange(10), 3), 0.01)
    out = backtest.run(backtest.long_short_weights(score), ret)
    assert out["turnover"].iloc[1:].abs().max() == pytest.approx(0)
    assert out["gross"].abs().max() == pytest.approx(0)  # equal returns cancel out


def test_turnover_full_when_ranks_flip():
    s = np.concatenate([np.arange(10), np.arange(10)[::-1], np.arange(10)])
    score, ret = _panel(s, 0.0)
    out = backtest.run(backtest.long_short_weights(score), ret, cost_bps=10)
    assert out["turnover"].iloc[1] == pytest.approx(1.0)
    assert out["cost"].iloc[1] == pytest.approx(4 * 10 / 1e4)


def test_returns_are_labelled_with_the_month_they_are_earned():
    score, ret = _panel(np.tile(np.arange(10), 3), 0.0)
    out = backtest.run(backtest.long_short_weights(score), ret)
    assert out.index[0] == DATES[1]


def test_split_factor_after():
    idx = pd.date_range("2020-01-01", periods=5, freq="D")
    splits = pd.DataFrame({"X": [0, 0, 4.0, 0, 2.0]}, index=idx)
    F = split_factor_after(splits)["X"]
    assert list(F.round(6)) == [8, 8, 2, 2, 1]


def test_clean_shares_drops_unit_errors_using_only_past_filings():
    from signals import clean_shares

    s = pd.DataFrame({"filed": pd.date_range("2015-01-01", periods=6, freq="90D"),
                      "shares_adj": [100.0, 101, 0.1, 102, 0, 103]})
    kept = clean_shares(s)["shares_adj"].tolist()
    assert kept == [100, 101, 102, 103]


def test_ff12_industry_mapping():
    from sec import ff12_industry

    out = ff12_industry(pd.Series([3571, 6020, 2834, 4911, 1311, 9999]))
    assert out.tolist() == ["BusEq", "Money", "Hlth", "Utils", "Enrgy", "Other"]


def test_beta_neutral_weights_have_zero_beta():
    score, _ = _panel(np.tile(np.arange(10), 3), 0.0)
    beta = pd.Series(np.tile(np.linspace(0.5, 2.0, 10), 3), index=score.index)
    w = backtest.beta_neutral(backtest.long_short_weights(score), beta)
    B = beta.unstack().reindex_like(w)
    assert np.allclose((w * B).sum(axis=1), 0)


def test_rank_score_ranks_within_each_date():
    from signals import rank_score

    idx = pd.MultiIndex.from_product([DATES[:2], list("ABCD")], names=["date", "ticker"])
    panel = pd.DataFrame({"vol": [4, 3, 2, 1, 1, 2, 3, 4.0]}, index=idx)
    s = rank_score(panel, "vol", sign=-1)
    assert s.loc[DATES[0], "D"] == s.max() and s.loc[DATES[1], "A"] == s.max()


# ---------- extensions: multiple testing and volatility management ----------

import extensions as ex  # noqa: E402


def test_psr_is_one_half_when_sharpe_equals_the_bar():
    r = pd.Series(rng.normal(0.01, 0.04, 600))
    sr = r.mean() / r.std()
    assert ex.probabilistic_sharpe(r, sr) == pytest.approx(0.5)
    assert ex.probabilistic_sharpe(r, 0.0) > 0.95


def test_luck_bar_rises_with_the_number_of_trials():
    trial_sr = pd.Series(rng.normal(0, 0.1, 50))
    assert ex.expected_max_sharpe(trial_sr, 100) > ex.expected_max_sharpe(trial_sr, 10) > 0


def test_effective_trials_between_one_and_n():
    x = rng.normal(0, 1, 500)
    same = pd.DataFrame({i: x for i in range(10)})
    indep = pd.DataFrame(rng.normal(0, 1, (500, 10)))
    assert ex.effective_trials(same) == pytest.approx(1.0)
    assert 9 < ex.effective_trials(indep) <= 10


def test_bootstrap_ci_covers_the_sample_sharpe():
    r = pd.Series(rng.normal(0.01, 0.04, 240))
    b = ex.bootstrap_sharpe(r, n_boot=2000)
    assert b["ci_low"] < metrics.sharpe(r) < b["ci_high"]


def test_realized_variance_per_month():
    days = pd.bdate_range("2020-01-01", "2020-02-29")
    d = pd.Series(np.where(np.arange(len(days)) % 2 == 0, 0.01, -0.01), index=days)
    rv = ex.realized_variance(d)
    jan = d.loc["2020-01"]
    assert rv.loc["2020-01-31"] == pytest.approx(jan.var() * len(jan))


def test_daily_strategy_return_uses_weights_only_after_the_rebalance():
    days = pd.bdate_range("2020-01-27", "2020-02-07")
    daily = pd.DataFrame({"A": 0.01, "B": -0.02}, index=days)
    w = pd.DataFrame({"A": [1.0], "B": [0.0]}, index=[pd.Timestamp("2020-01-31")])
    out = ex.strategy_daily_returns(w, daily)
    assert out.index[0] == pd.Timestamp("2020-02-03")  # first day after the month-end close
    assert (out == 0.01).all()
