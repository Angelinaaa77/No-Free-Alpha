"""Figures for the report. Run after pipeline.py:  python src/plots.py"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
from statsmodels.stats.multitest import multipletests  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from backtest import Config, simulate_pair  # noqa: E402
from data import PROJECT_ROOT, load_prices, sub_industry_map  # noqa: E402
from metrics import rolling_sharpe  # noqa: E402
from selection import make_periods  # noqa: E402

OUT = PROJECT_ROOT / "outputs"
SCREEN = PROJECT_ROOT / "data" / "screens" / "screen_lookback252.csv.gz"

NET, GROSS, GREY, TEXT, TEXT2 = "#257de0", "#f47230", "#9a9a9a", "#191919", "#666666"
IS_END = pd.Timestamp("2014-12-31")

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 150, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#c8c8c8", "axes.labelcolor": TEXT2, "axes.titlecolor": TEXT,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True, "grid.color": "#ececec",
    "grid.linewidth": 0.8, "lines.linewidth": 2, "legend.frameon": False, "font.size": 10,
})


def _shade_oos(ax):
    ax.axvspan(IS_END, ax.get_xlim()[1] if False else pd.Timestamp("2025-12-31"), color="#f3f3f3", zorder=0)
    ax.axvline(IS_END, color=GREY, lw=1, ls="--")
    ymax = ax.get_ylim()[1]
    ax.text(IS_END - pd.Timedelta(days=60), ymax, "In-sample ", ha="right", va="top", color=TEXT2, fontsize=9)
    ax.text(IS_END + pd.Timedelta(days=60), ymax, " Out-of-sample", ha="left", va="top", color=TEXT2, fontsize=9)


def equity_curves(daily):
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for col, color, name in (("gross_ret", GROSS, "Before costs"), ("net_ret", NET, "After costs")):
        eq = (1 + daily[col]).cumprod()
        ax.plot(eq.index, eq, color=color, label=name)
        ax.annotate(f"{name}: {eq.iloc[-1] - 1:+.1%}", (eq.index[-1], eq.iloc[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", color=TEXT, fontsize=9)
    ax.axhline(1, color=GREY, lw=1)
    _shade_oos(ax)
    ax.set_title("Portfolio growth of $1, frozen configuration, 2002-2025")
    ax.set_ylabel("Equity")
    ax.legend(loc="lower left")
    fig.savefig(OUT / "equity_curve_gross_vs_net.png"); plt.close(fig)


def rolling_sharpe_plot(daily):
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for col, color, name in (("gross_ret", GROSS, "Before costs"), ("net_ret", NET, "After costs")):
        rs = rolling_sharpe(daily[col])
        ax.plot(rs.index, rs, color=color, label=name)
    ax.axhline(0, color=TEXT2, lw=1)
    _shade_oos(ax)
    ax.set_title("Rolling three-year Sharpe ratio")
    ax.set_ylabel("Annualized Sharpe (zero cash benchmark)")
    ax.legend(loc="lower left")
    fig.savefig(OUT / "rolling_sharpe_decay.png"); plt.close(fig)


def annual_bars():
    a = pd.read_csv(OUT / "annual_gross_vs_net.csv", index_col=0)
    x = np.arange(len(a)); w = 0.4
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar(x - w / 2 - 0.01, a["gross_return"] * 100, w, color=GROSS, label="Before costs")
    ax.bar(x + w / 2 + 0.01, a["net_return"] * 100, w, color=NET, label="After costs")
    ax.axhline(0, color=TEXT2, lw=1)
    ax.axvline(np.flatnonzero(a.index == 2014)[0] + 0.5, color=GREY, lw=1, ls="--")
    ax.set_xticks(x, a.index, rotation=90)
    ax.set_title("Annual portfolio return")
    ax.set_ylabel("Return (%)")
    ax.legend(loc="upper right")
    fig.savefig(OUT / "annual_gross_vs_net.png"); plt.close(fig)


def pass_rate_plot(screen):
    g = screen.groupby("period")
    r = pd.DataFrame({
        "tests": g.size(),
        "pass_rate": g["pvalue"].apply(lambda p: (p < 0.05).mean()),
        "bh_survivors": g["pvalue"].apply(lambda p: int(multipletests(p, 0.05, "fdr_bh")[0].sum())),
        "holm_survivors": g["pvalue"].apply(lambda p: int(multipletests(p, 0.05, "holm")[0].sum())),
    })
    r.to_csv(OUT / "cointegration_pass_rates.csv")
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    x = np.arange(len(r))
    axes[0].plot(x, r["pass_rate"] * 100, color=NET, marker="o", ms=4, label="Pairs with p < 0.05")
    axes[0].axhline(5, color=GROSS, lw=2, ls="--", label="Expected by chance (5%)")
    axes[0].set_ylabel("% of tested pairs")
    axes[0].set_title("Engle-Granger pass rate versus the false-positive rate")
    axes[0].legend(loc="upper right")
    axes[1].bar(x, r["bh_survivors"], color=NET, width=0.8)
    axes[1].axhline(20, color=TEXT2, lw=1, ls=":")
    axes[1].text(0, 20.5, "pairs traded per period (20)", color=TEXT2, fontsize=9, va="bottom")
    axes[1].set_ylabel("Pairs surviving\nBenjamini-Hochberg")
    axes[1].set_xticks(x[::2], r.index[::2], rotation=90)
    for ax in axes:
        ax.axvline(np.flatnonzero(r.index == "2014H2")[0] + 0.5, color=GREY, lw=1, ls="--")
    fig.savefig(OUT / "cointegration_pass_rate.png"); plt.close(fig)


def correlation_vs_cointegration(screen, period="2015H1"):
    s = screen[screen["period"] == period]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(s["return_corr"], s["pvalue"], s=10, color=NET, alpha=0.45, edgecolors="none")
    ax.axhline(0.05, color=GROSS, lw=1.5, ls="--")
    ax.text(s["return_corr"].min(), 0.06, "p = 0.05", color=TEXT2, fontsize=9)
    ax.set_yscale("log")
    ax.set_xlabel("Daily log-return correlation (formation window)")
    ax.set_ylabel("Engle-Granger p-value (log scale)")
    ax.set_title(f"High correlation does not imply cointegration ({period} formation)")
    hi = s[s["return_corr"] > 0.8]
    ax.text(0.02, 0.02, f"Pairs with correlation > 0.8: {len(hi)}, of which p < 0.05: {(hi.pvalue < 0.05).sum()}",
            transform=ax.transAxes, color=TEXT, fontsize=9)
    fig.savefig(OUT / "correlation_vs_cointegration.png"); plt.close(fig)
    rho = s[["return_corr", "pvalue"]].corr(method="spearman").iloc[0, 1]
    return rho


def pvalue_heatmap(screen, period="2015H1"):
    """Heatmap of p-values inside the largest sub-industry of one formation window."""
    s = screen[screen["period"] == period]
    group = s["sub_industry"].value_counts().idxmax()
    g = s[s["sub_industry"] == group]
    names = sorted(set(g["y"]) | set(g["x"]))
    m = pd.DataFrame(np.nan, index=names, columns=names)
    for r in g.itertuples():
        m.loc[r.y, r.x] = m.loc[r.x, r.y] = r.pvalue
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(m.values, cmap="Blues_r", vmin=0, vmax=0.5)
    ax.set_xticks(range(len(names)), names, rotation=90); ax.set_yticks(range(len(names)), names)
    ax.grid(False)
    for i in range(len(names)):
        for j in range(len(names)):
            v = m.values[i, j]
            if np.isfinite(v) and v < 0.05:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white")
    fig.colorbar(im, ax=ax, label="Engle-Granger p-value (capped at 0.5)", shrink=0.8)
    ax.set_title(f"Cointegration p-values: {group}, {period} formation")
    fig.savefig(OUT / "pvalue_heatmap.png"); plt.close(fig)
    s.sort_values("pvalue").head(30).to_csv(OUT / "cointegration_pvalues_top30.csv", index=False)


def sensitivity_heatmaps(frozen_p):
    for sample in ("is", "oos"):
        g = pd.read_csv(OUT / f"{sample}_grid_search.csv")
        g = g[np.isclose(g["pvalue_max"], frozen_p)]
        m = g.pivot(index="entry", columns="exit", values="sharpe").sort_index(ascending=False)
        fig, ax = plt.subplots(figsize=(5.5, 4.2))
        lim = 0.7
        im = ax.imshow(m.values, cmap="RdBu", norm=TwoSlopeNorm(0, -lim, lim))
        ax.set_xticks(range(m.shape[1]), [f"{c:g}" for c in m.columns])
        ax.set_yticks(range(m.shape[0]), [f"{i:g}" for i in m.index])
        ax.set_xlabel("Exit |z|"); ax.set_ylabel("Entry |z|"); ax.grid(False)
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                ax.text(j, i, f"{m.values[i, j]:.2f}", ha="center", va="center", color=TEXT, fontsize=10)
        fig.colorbar(im, ax=ax, label="Net Sharpe ratio")
        label = "In-sample 2002-2014" if sample == "is" else "Out-of-sample 2015-2025"
        ax.set_title(f"Threshold sensitivity, {label}")
        fig.savefig(OUT / f"sensitivity_entry_exit_{sample}.png"); plt.close(fig)


def cost_plot():
    c = pd.read_csv(OUT / "cost_sensitivity.csv")
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for sample, color, name in (("is", GROSS, "In-sample 2002-2014"), ("oos", NET, "Out-of-sample 2015-2025")):
        d = c[c["sample"] == sample]
        ax.plot(d["cost_bps"], d["annual_return"] * 100, color=color, marker="o", ms=6, label=name)
    ax.axhline(0, color=TEXT2, lw=1)
    ax.set_xlabel("Transaction cost per leg per execution (bps)")
    ax.set_ylabel("Annualized net return (%)")
    ax.set_title("Cost sensitivity of the frozen configuration")
    ax.legend()
    fig.savefig(OUT / "cost_sensitivity.png"); plt.close(fig)


def persistence_plot():
    p = pd.read_csv(OUT / "oos_cointegration_persistence.csv")
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.hist(p["trading_pvalue"], bins=np.linspace(0, 1, 21), color=NET, edgecolor="white", linewidth=2)
    ax.axvline(0.05, color=GROSS, lw=1.5, ls="--")
    share = (p["trading_pvalue"] < 0.05).mean()
    ax.set_title("Do selected pairs stay cointegrated out of sample?")
    ax.set_xlabel("Engle-Granger p-value re-estimated on the trading window")
    ax.set_ylabel("Number of selected pairs")
    ax.text(0.98, 0.95, f"{share:.1%} of {len(p)} pairs still have p < 0.05",
            transform=ax.transAxes, ha="right", va="top", color=TEXT)
    fig.savefig(OUT / "oos_cointegration_persistence.png"); plt.close(fig)


def example_pair(cfg: Config, period_label="2015H1"):
    """Spread and z-score for the top-ranked pair of the first out-of-sample period."""
    prices = load_prices()
    pairs = pd.read_csv(OUT / "selected_pairs.csv")
    row = pairs[pairs["period"] == period_label].sort_values("pvalue").iloc[0]
    period = next(p for p in make_periods(prices.index, cfg.lookback, 2015, 2015) if p.label == period_label)
    win = prices.iloc[period.form_start:period.trade_end][[row.y, row.x]].ffill()
    spread = np.log(win[row.y]) - row.alpha - row.beta * np.log(win[row.x])
    z = (spread - row.spread_mean) / row.spread_std
    trade = prices.iloc[period.trade_start:period.trade_end][[row.y, row.x]].ffill()
    daily, trades = simulate_pair(trade[row.y].to_numpy(), trade[row.x].to_numpy(), trade.index,
                                  row.beta, row.alpha, row.spread_mean, row.spread_std, cfg)
    start = prices.index[period.trade_start]

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(spread.index, spread, color=NET, lw=1.5)
    ax.axhline(row.spread_mean, color=TEXT2, lw=1)
    ax.axvline(start, color=GREY, ls="--", lw=1)
    ax.set_title(f"Spread: log({row.y}) - {row.beta:.2f} log({row.x}) - {row.alpha:.2f}, "
                 f"formation p = {row.pvalue:.4f}")
    ax.text(start, ax.get_ylim()[1], "  trading window", va="top", color=TEXT2, fontsize=9)
    fig.savefig(OUT / "example_pair_spread.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(z.index, z, color=NET, lw=1.5, label="z-score")
    for lvl, ls, name in ((cfg.entry, "--", "entry"), (cfg.exit, ":", "exit"), (cfg.stop, "-", "stop")):
        for sgn in ((1, -1) if lvl else (1,)):
            ax.axhline(sgn * lvl, color=GROSS if name != "exit" else TEXT2, ls=ls, lw=1)
        ax.text(z.index[0], lvl, f" {name} ±{lvl:g}", va="bottom", color=TEXT2, fontsize=8)
    for tr in trades:
        ax.scatter(tr["entry_date"], z.loc[tr["entry_date"]], marker="^" if tr["direction"] > 0 else "v",
                   s=70, color=TEXT, zorder=5)
        ax.scatter(tr["exit_date"], z.loc[tr["exit_date"]], marker="o", s=50, facecolor="white",
                   edgecolor=TEXT, zorder=5)
    ax.axvline(start, color=GREY, ls="--", lw=1)
    ax.set_title(f"z-score with thresholds: {row.y} / {row.x}\n"
                 "triangles = entries, circles = exits, plotted at the execution close one session after the signal",
                 fontsize=11)
    fig.savefig(OUT / "example_pair_zscore.png"); plt.close(fig)
    return row.y, row.x, trades


def main():
    import json
    frozen = json.loads((OUT / "frozen_config.json").read_text())
    cfg = Config(**{k: (np.inf if v is None else v) for k, v in frozen.items()})
    daily = pd.read_csv(OUT / "daily_returns_full.csv", index_col=0, parse_dates=True)
    screen = pd.read_csv(SCREEN)
    equity_curves(daily); rolling_sharpe_plot(daily); annual_bars()
    pass_rate_plot(screen); pvalue_heatmap(screen)
    rho = correlation_vs_cointegration(screen)
    sensitivity_heatmaps(cfg.pvalue_max); cost_plot(); persistence_plot()
    y, x, trades = example_pair(cfg)
    print("spearman corr vs p:", round(rho, 3), "| example pair:", y, x, "trades:", len(trades))


if __name__ == "__main__":
    main()
