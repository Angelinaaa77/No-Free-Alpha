"""Stage 2 study: universes, factor backtests, in/out-of-sample split and robustness tables."""
from __future__ import annotations

import numpy as np
import pandas as pd

import backtest as bt
import metrics
import signals
from data import PROCESSED, load_french

START, END = "2010-12-31", "2026-09-30"  # signal dates; returns are earned Jan 2011 - Oct 2026
IS_END = "2018-12-31"                     # in-sample 2011-2018 (96 months), out-of-sample 2019-2026
SELECT_SHARPE = 0.3                       # in-sample Sharpe needed to enter the designed blend


def load_panel() -> pd.DataFrame:
    """Cached stock-month panel (rebuilt from the data files if missing, ~10 seconds)."""
    path = PROCESSED / "panel.parquet"
    if not path.exists():
        signals.build_panel().to_parquet(path)
    return pd.read_parquet(path).loc[START:END]


def run_factor(score: pd.Series, U: pd.DataFrame, beta_neutral: bool = True, cost_bps: float = bt.COST_BPS,
               value_weight: bool = False, n: int = bt.N_GROUPS) -> pd.DataFrame:
    """Monthly long-short backtest: top vs bottom quintile, rebalanced every month-end."""
    w = bt.long_short_weights(score, n=n, mcap=U["mcap"] if value_weight else None)
    if beta_neutral:
        w = bt.beta_neutral(w, U["beta"])
    return bt.run(w, U["ret_next"], cost_bps=cost_bps)


def summary(res: pd.DataFrame, ff: pd.DataFrame) -> dict:
    """Headline numbers for one backtest (net of costs unless stated)."""
    r = res["net"]
    span = bt.spanning_regression(r, ff)
    return {"ann_return": metrics.ann_return(r), "gross_return": 12 * res["gross"].mean(),
            "ann_vol": np.sqrt(12) * r.std(), "sharpe": metrics.sharpe(r),
            "sharpe_IS": metrics.sharpe(r.loc[:IS_END]), "sharpe_OOS": metrics.sharpe(r.loc[IS_END:].iloc[1:]),
            "max_drawdown": metrics.max_drawdown(r), "turnover": res["turnover"].iloc[1:].mean(),
            "cost_per_year": 12 * res["cost"].mean(),
            "alpha_FF6": span["alpha_ann"], "alpha_t": span["alpha_t"], "r2_FF6": span["r2"],
            "b_MKT": span["b_MKT"]}


def factor_table(scores: pd.DataFrame, U: pd.DataFrame, ff: pd.DataFrame, **kw) -> tuple[pd.DataFrame, dict]:
    results = {c: run_factor(scores[c], U, **kw) for c in scores.columns}
    return pd.DataFrame({c: summary(r, ff) for c, r in results.items()}).T, results


def construction_grid(U: pd.DataFrame) -> pd.DataFrame:
    """Sharpe of every factor under 4 portfolio constructions, in and out of sample."""
    out = {}
    for name, sector, beta in [("plain", False, False), ("sector-neutral", True, False),
                               ("beta-neutral", False, True), ("sector + beta-neutral", True, True)]:
        S = signals.all_scores(U, by_sector=sector)
        for c in S.columns:
            r = run_factor(S[c], U, beta_neutral=beta)["net"]
            out[(c, name, "IS")] = metrics.sharpe(r.loc[:IS_END])
            out[(c, name, "OOS")] = metrics.sharpe(r.loc[IS_END:].iloc[1:])
    return pd.Series(out).unstack([1, 2])


def select_in_sample(grid: pd.DataFrame, construction: str = "beta-neutral") -> list[str]:
    """Base factors whose in-sample Sharpe clears the bar. Uses 2011-2018 data only."""
    is_sharpe = grid[(construction, "IS")].reindex(list(signals.BASE_FACTORS))
    return is_sharpe[is_sharpe > SELECT_SHARPE].sort_values(ascending=False).index.tolist()


def add_composite(scores: pd.DataFrame, name: str, parts: list[str]) -> pd.DataFrame:
    avg = scores[parts].mean(axis=1).where(scores[parts].notna().sum(axis=1) >= len(parts) / 2)
    scores[name] = avg.groupby(level="date").rank(pct=True) - 0.5
    return scores


def rank_ic(score: pd.Series, ret_next: pd.Series) -> pd.Series:
    """Monthly Spearman correlation between the score and next month's return."""
    df = pd.DataFrame({"s": score, "r": ret_next}).dropna()
    return df.groupby(level="date").apply(lambda g: g["s"].corr(g["r"], method="spearman"))


def ic_table(scores: pd.DataFrame, U: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for c in scores.columns:
        ic = rank_ic(scores[c], U["ret_next"])
        rows[c] = {"mean_IC": ic.mean(), "IC_t": ic.mean() / ic.std() * np.sqrt(len(ic)),
                   "IC_positive": (ic > 0).mean()}
    return pd.DataFrame(rows).T


def quintile_table(scores: pd.DataFrame, U: pd.DataFrame) -> pd.DataFrame:
    """Annualised mean return of each quintile (equal-weighted), per factor."""
    return pd.concat({c: bt.quantile_returns(scores[c], U["ret_next"]).mean() * 12
                      for c in scores.columns}).unstack()


def sector_table(score: pd.Series, U: pd.DataFrame, n: int = 3) -> pd.DataFrame:
    """Beta-neutral long-short inside each FF12 industry (top vs bottom third)."""
    rows = {}
    for sec, g in U.groupby("sector"):
        s = score.reindex(g.index)
        if s.groupby(level="date").count().median() < 9:
            continue
        r = run_factor(s, g, n=n)["net"]
        rows[sec] = {"ann_return": metrics.ann_return(r), "sharpe": metrics.sharpe(r),
                     "stocks": int(s.groupby(level="date").count().median())}
    return pd.DataFrame(rows).T.sort_values("sharpe")


def vs_benchmark(curves: pd.DataFrame, rf: pd.Series, long_short: list[str]) -> pd.DataFrame:
    """Performance table: long-short series are already excess returns, the rest pay rf first."""
    rows = {c: metrics.perf_summary(curves[c], None if c in long_short else rf) for c in curves}
    return pd.DataFrame(rows).T


def cost_grid(score: pd.Series, U: pd.DataFrame, costs=(0, 5, 10, 20, 30, 50)) -> pd.Series:
    return pd.Series({c: metrics.sharpe(run_factor(score, U, cost_bps=c)["net"]) for c in costs})


# ---------- survivorship-free long history (Ken French characteristic sorts) ----------

FRENCH_SORTS = {
    "Momentum": ("10_Portfolios_Prior_12_2", "Hi PRIOR", "Lo PRIOR"),
    "Low volatility": ("Portfolios_Formed_on_VAR", "Lo 10", "Hi 10"),
    "Value (B/M)": ("Portfolios_Formed_on_BE-ME", "Hi 10", "Lo 10"),
    "Earnings yield": ("Portfolios_Formed_on_E-P", "Hi 10", "Lo 10"),
    "Profitability": ("Portfolios_Formed_on_OP", "Hi 10", "Lo 10"),
    "Low investment": ("Portfolios_Formed_on_INV", "Lo 10", "Hi 10"),
}


def french_long_short() -> pd.DataFrame:
    """Top-minus-bottom decile returns, value-weighted, all US stocks (no survivorship bias)."""
    out = {}
    for name, (dataset, top, bottom) in FRENCH_SORTS.items():
        d = load_french(dataset)
        out[name] = d[top] - d[bottom]
    return pd.DataFrame(out).loc["1963-07":]
