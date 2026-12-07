"""End-to-end research pipeline: screening, in-sample optimization, frozen out-of-sample test.

Run from the project root:  python src/pipeline.py
All tables are written to outputs/; figures are produced by plots.py (called at the end).
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from backtest import Config, run_backtest  # noqa: E402
from data import DATA_DIR, PROJECT_ROOT, load_prices, sub_industry_map  # noqa: E402
from metrics import annual_table, summarize  # noqa: E402
from selection import engle_granger, make_periods, screen_all  # noqa: E402

OUT = PROJECT_ROOT / "outputs"
CACHE = DATA_DIR / "screens"

FIRST_YEAR, LAST_YEAR = 2002, 2025
IS_LAST_YEAR = 2014                     # in-sample: 2002-2014, out-of-sample: 2015-2025
LOOKBACKS = (126, 252, 504)

GRID = {"pvalue_max": (0.01, 0.05, 0.10), "entry": (1.5, 2.0, 2.5), "exit": (0.0, 0.25, 0.5)}
SECONDARY = {"lookback": LOOKBACKS, "stop": (3.0, 4.0, np.inf), "max_hold": (20, 60, 10_000)}
COSTS_BPS = (0.0, 2.5, 5.0, 10.0, 20.0)


# ---------------------------------------------------------------- data and screening
def load_inputs():
    prices = load_prices()
    return prices, np.log(prices), sub_industry_map()


def get_screen(log_prices, groups, lookback: int) -> pd.DataFrame:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"screen_lookback{lookback}.csv.gz"
    if path.exists():
        return pd.read_csv(path)
    periods = make_periods(log_prices.index, lookback, FIRST_YEAR, LAST_YEAR)
    screen = screen_all(log_prices, periods, groups)
    screen.to_csv(path, index=False, float_format="%.8g")
    return pd.read_csv(path)  # reload so cold and cached runs use identical (rounded) inputs


def split_periods(index, lookback):
    periods = make_periods(index, lookback, FIRST_YEAR, LAST_YEAR)
    is_p = [p for p in periods if int(p.label[:4]) <= IS_LAST_YEAR]
    oos_p = [p for p in periods if int(p.label[:4]) > IS_LAST_YEAR]
    return is_p, oos_p


class Runner:
    """Caches screens and runs configurations on the in-sample or out-of-sample periods."""

    def __init__(self):
        self.prices, self.log_prices, self.groups = load_inputs()
        self.screens = {lb: get_screen(self.log_prices, self.groups, lb) for lb in LOOKBACKS}

    def run(self, cfg: Config, sample: str):
        is_p, oos_p = split_periods(self.prices.index, cfg.lookback)
        periods = {"is": is_p, "oos": oos_p, "full": is_p + oos_p}[sample]
        return run_backtest(self.prices, self.screens[cfg.lookback], periods, cfg)

    def stats(self, cfg: Config, sample: str) -> dict:
        res = self.run(cfg, sample)
        s = summarize(res.daily, res.trades)
        s["gross_sharpe"] = summarize(res.daily, res.trades, "gross_ret")["sharpe"]
        s["gross_annual_return"] = summarize(res.daily, res.trades, "gross_ret")["annual_return"]
        return s


def grid_search(runner: Runner, base: Config, sample: str) -> pd.DataFrame:
    rows = []
    for values in itertools.product(*GRID.values()):
        cfg = base.with_(**dict(zip(GRID.keys(), values)))
        rows.append({**dict(zip(GRID.keys(), values)), **runner.stats(cfg, sample)})
    return pd.DataFrame(rows)


def optimize_in_sample(runner: Runner) -> tuple[Config, pd.DataFrame, pd.DataFrame]:
    """Stage 1: full grid on (p-value, entry, exit). Stage 2: one pass over secondary
    parameters, each varied with the others held at their current best. Objective: IS net Sharpe."""
    base = Config()
    grid = grid_search(runner, base, "is")
    best = grid.loc[grid["sharpe"].idxmax()]
    cfg = base.with_(pvalue_max=float(best.pvalue_max), entry=float(best.entry), exit=float(best.exit))
    sec_rows = []
    for name, values in SECONDARY.items():
        trial = []
        for v in values:
            c = cfg.with_(**{name: v})
            s = runner.stats(c, "is")
            trial.append((s["sharpe"], v))
            sec_rows.append({"parameter": name, "value": v, **s})
        cfg = cfg.with_(**{name: max(trial, key=lambda t: t[0])[1]})
    return cfg, grid, pd.DataFrame(sec_rows)


# ---------------------------------------------------------------- diagnostics
def oos_cointegration_persistence(runner: Runner, cfg: Config, res) -> pd.DataFrame:
    """Re-test each selected out-of-sample pair on its own trading window."""
    is_p, oos_p = split_periods(runner.prices.index, cfg.lookback)
    by_label = {p.label: p for p in oos_p}
    rows = []
    for row in res.pairs[res.pairs["period"].isin(by_label)].itertuples():
        p = by_label[row.period]
        w = runner.log_prices.iloc[p.trade_start:p.trade_end][[row.y, row.x]].dropna()
        retest = engle_granger(w[row.y].to_numpy(), w[row.x].to_numpy())
        rows.append({"period": row.period, "y": row.y, "x": row.x, "formation_pvalue": row.pvalue,
                     "trading_pvalue": retest["pvalue"], "formation_beta": row.beta,
                     "trading_beta": retest["beta"]})
    return pd.DataFrame(rows)


def perf_row(label, res):
    s = summarize(res.daily, res.trades)
    g = summarize(res.daily, res.trades, "gross_ret")
    return {"sample": label, "gross_annual_return": g["annual_return"], "gross_sharpe": g["sharpe"], **s}


def main():
    OUT.mkdir(exist_ok=True)
    runner = Runner()

    # 1. In-sample optimization (2002-2014 only)
    cfg, is_grid, is_secondary = optimize_in_sample(runner)
    is_grid.to_csv(OUT / "is_grid_search.csv", index=False)
    is_secondary.to_csv(OUT / "is_secondary_parameters.csv", index=False)
    frozen = {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in cfg.__dict__.items()}
    (OUT / "frozen_config.json").write_text(json.dumps(frozen, indent=2))

    # 2. Frozen configuration: in-sample, out-of-sample and continuous history
    res_is, res_oos, res_full = (runner.run(cfg, s) for s in ("is", "oos", "full"))
    pd.DataFrame([perf_row("In-sample 2002-2014", res_is), perf_row("Out-of-sample 2015-2025", res_oos)]) \
        .to_csv(OUT / "performance_is_vs_oos.csv", index=False)
    res_full.daily.to_csv(OUT / "daily_returns_full.csv")
    res_full.trades.to_csv(OUT / "trade_log.csv", index=False)
    res_full.pairs.to_csv(OUT / "selected_pairs.csv", index=False)
    annual_table(res_full.daily).to_csv(OUT / "annual_gross_vs_net.csv")

    # 3. Descriptive out-of-sample grid (after freezing; not used for selection)
    grid_search(runner, cfg, "oos").to_csv(OUT / "oos_grid_search.csv", index=False)

    # 4. Cost and execution-lag sensitivity of the frozen configuration
    rows = []
    for bps in COSTS_BPS:
        for sample in ("is", "oos"):
            rows.append({"cost_bps": bps, "sample": sample, **runner.stats(cfg.with_(cost_bps=bps), sample)})
    pd.DataFrame(rows).to_csv(OUT / "cost_sensitivity.csv", index=False)
    rows = [{"lag": lag, "sample": s, **runner.stats(cfg.with_(lag=lag), s)}
            for lag in (0, 1) for s in ("is", "oos")]
    pd.DataFrame(rows).to_csv(OUT / "lag_sensitivity.csv", index=False)

    # 5. Do pairs remain cointegrated out of sample?
    oos_cointegration_persistence(runner, cfg, res_oos).to_csv(OUT / "oos_cointegration_persistence.csv", index=False)

    print("Frozen config:", frozen)
    print(pd.read_csv(OUT / "performance_is_vs_oos.csv").T)


if __name__ == "__main__":
    main()
