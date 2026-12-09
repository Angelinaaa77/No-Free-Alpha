"""All figures. Each function saves a PNG to outputs/ and returns the figure."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter, PercentFormatter

from data import OUTPUTS
from metrics import drawdown, monthly_table, wealth

# fixed categorical order: a series keeps its color in every chart
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
FACTOR_COLORS = dict(zip(["MKT", "SMB", "HML", "RMW", "CMA", "MOM"], SERIES))
MODEL_COLORS = dict(zip(["CAPM", "FF3", "Carhart", "FF5", "FF5+MOM"], SERIES))
GRAY, INK, MUTED = "#9c9c9c", "#191919", "#666666"
DIVERGING = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef", "#f4a0a0", "#c93435"])
SEQUENTIAL = LinearSegmentedColormap.from_list("seq", ["#eef5fe", "#84b9f3", "#257de0", "#0e3d7e"])
pct = PercentFormatter(1.0, decimals=0)


def set_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
        "axes.edgecolor": "#cccccc", "grid.color": "#ececec", "axes.titleweight": "bold",
        "axes.titlesize": 12, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
        "text.color": INK, "lines.linewidth": 1.8, "legend.frameon": False,
    })


def _save(fig, name: str):
    OUTPUTS.mkdir(exist_ok=True)
    fig.savefig(OUTPUTS / f"{name}.png")
    return fig


def _color(name: str, i: int) -> str:
    return FACTOR_COLORS.get(name, MODEL_COLORS.get(name, SERIES[i % len(SERIES)]))


# ---------- Stage 1 ----------

def _end_labels(ax, items, min_gap: float = 0.045):
    """Direct labels at the right end of lines, nudged apart so they never overlap.

    items: list of (text, x, y). Spacing is enforced in axes-fraction units.
    """
    if not items:
        return
    to_ax = ax.transAxes.inverted()
    pts = []
    for text, x, y in items:
        disp = ax.transData.transform((ax.get_xlim()[0], y))
        pts.append([text, x, y, to_ax.transform(disp)[1]])
    pts.sort(key=lambda p: p[3])
    for i in range(1, len(pts)):
        pts[i][3] = max(pts[i][3], pts[i - 1][3] + min_gap)
    for text, x, y, fy in pts:
        ax.annotate(text, xy=(x, y), xytext=(1.005, fy), textcoords="axes fraction",
                    va="center", fontsize=8, color=INK)



def factor_cumulative(factors: pd.DataFrame, name: str = "factor_cumulative", title: str | None = None):
    """Growth of $1 in each factor (log scale)."""
    fig, ax = plt.subplots(figsize=(10, 5))
    labels = []
    for i, c in enumerate(factors.columns):
        w = wealth(factors[c])
        ax.plot(w.index, w, color=_color(c, i), label=c)
        labels.append((f"{c} ${w.iloc[-1]:,.1f}", w.index[-1], w.iloc[-1]))
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:g}"))
    ax.set_title(title or f"Growth of $1 in each factor, {factors.index[0]:%b %Y} to {factors.index[-1]:%b %Y}")
    ax.set_ylabel("value of $1 (log scale)")
    ax.legend(ncol=len(factors.columns), loc="upper left")
    fig.canvas.draw()
    _end_labels(ax, labels)
    return _save(fig, name)


def correlation_matrix(df: pd.DataFrame, name: str, title: str, figsize=(6.5, 5.5)):
    corr = df.corr()
    fig, ax = plt.subplots(figsize=figsize)
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(corr, mask=mask, cmap=DIVERGING, vmin=-1, vmax=1, annot=True, fmt=".2f",
                linewidths=2, linecolor="white", cbar_kws={"shrink": 0.7}, ax=ax, annot_kws={"size": 8})
    ax.set_title(title)
    return _save(fig, name)


def r2_comparison(r2: pd.DataFrame, name: str = "r2_comparison"):
    """Grouped bars: average R-squared by model (columns) for each asset group (rows)."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    n = len(r2.columns)
    width = 0.8 / n
    x = np.arange(len(r2))
    for i, m in enumerate(r2.columns):
        bars = ax.bar(x + (i - (n - 1) / 2) * width, r2[m], width * 0.92, color=_color(m, i), label=m)
        ax.bar_label(bars, labels=[f"{v:.2f}" for v in r2[m]], fontsize=7, padding=2, color=MUTED)
    ax.set_xticks(x, r2.index)
    ax.yaxis.set_major_formatter(pct)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("average R-squared")
    ax.set_title("More factors explain more of the variation, most of all for diversified portfolios")
    ax.legend(ncol=n, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    return _save(fig, name)


def alpha_grid(table: pd.DataFrame, models=("CAPM", "FF3", "FF5"), name: str = "alpha_grid_25"):
    """5x5 heatmaps of annualised alpha for the 25 size x book-to-market portfolios."""
    fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 4.4), sharey=True)
    for ax, m in zip(axes, models):
        t = table[table["model"] == m].set_index("asset")
        a = (12 * t["alpha"]).to_numpy().reshape(5, 5)
        tt = t["alpha_t"].to_numpy().reshape(5, 5)
        annot = np.array([[f"{a[i, j]:.1%}" + ("*" if abs(tt[i, j]) > 1.96 else "") for j in range(5)]
                          for i in range(5)])
        sns.heatmap(a, annot=annot, fmt="", cmap=DIVERGING, vmin=-0.08, vmax=0.08, cbar=ax is axes[-1],
                    linewidths=2, linecolor="white", ax=ax, annot_kws={"size": 8},
                    cbar_kws={"format": pct, "label": "annual alpha"})
        ax.set_title(f"{m}: mean |alpha| {np.abs(a).mean():.1%}/yr")
        ax.set_xticklabels(["Growth", "2", "3", "4", "Value"])
        ax.set_yticklabels(["Small", "2", "3", "4", "Big"], rotation=0)
        ax.set_xlabel("book-to-market")
    axes[0].set_ylabel("size")
    fig.suptitle("Alphas of the 25 size x value portfolios (* = |t| > 1.96)", fontweight="bold", y=1.02)
    return _save(fig, name)


def stock_r2(table: pd.DataFrame, name: str = "r2_stocks"):
    piv = table.pivot(index="asset", columns="model", values="r2")[list(MODEL_COLORS)]
    piv = piv.sort_values("FF5+MOM")
    fig, ax = plt.subplots(figsize=(9, 5))
    y = np.arange(len(piv))
    for i, m in enumerate(["CAPM", "FF3", "FF5+MOM"]):
        ax.scatter(piv[m], y, color=_color(m, i), s=60, label=m, zorder=3, edgecolor="white", linewidth=1.5)
    ax.hlines(y, piv["CAPM"], piv["FF5+MOM"], color="#dddddd", linewidth=2, zorder=1)
    ax.set_yticks(y, piv.index)
    ax.xaxis.set_major_formatter(pct)
    ax.set_xlabel("R-squared")
    ax.set_title("Single stocks: extra factors help, but most risk stays stock-specific")
    ax.legend(loc="lower right")
    return _save(fig, name)


def rolling_exposures(betas: dict[str, pd.DataFrame], name: str = "rolling_betas", window: int = 60):
    """One panel per asset, one line per factor beta."""
    n = len(betas)
    cols = 2
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(12, 3.4 * rows), sharex=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, (asset, b) in zip(axes, betas.items()):
        for i, c in enumerate([c for c in b.columns if c != "const"]):
            ax.plot(b.index, b[c], color=_color(c, i), label=c, linewidth=1.5)
        ax.axhline(0, color=GRAY, linewidth=0.8)
        ax.set_title(asset)
    for ax in axes[n:]:
        ax.axis("off")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=len(labels), loc="lower center", bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"Rolling {window}-month factor betas", fontweight="bold")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return _save(fig, name)


def risk_shares(shares: pd.DataFrame, name: str = "risk_decomposition", title: str = ""):
    """Stacked horizontal bars: share of return variance from each factor and the residual."""
    order = [c for c in shares.columns if c != "residual"] + ["residual"]
    shares = shares[order]
    fig, ax = plt.subplots(figsize=(10, 0.42 * len(shares) + 1.8))
    left = np.zeros(len(shares))
    for i, c in enumerate(order):
        vals = shares[c].clip(lower=0).to_numpy()
        color = "#dedede" if c == "residual" else _color(c, i)
        ax.barh(shares.index, vals, left=left, color=color, label=c, edgecolor="white", linewidth=1.5)
        left += vals
    ax.xaxis.set_major_formatter(pct)
    ax.set_xlim(0, 1)
    ax.invert_yaxis()
    ax.set_xlabel("share of monthly return variance (FF5+MOM)")
    ax.set_title(title or "Which factors drive each asset's risk")
    ax.legend(ncol=len(order), loc="upper center", bbox_to_anchor=(0.5, -0.06 - 0.6 / len(shares)))
    return _save(fig, name)


def residual_plots(resid: pd.Series, fitted: pd.Series, asset: str, name: str = "residuals"):
    from scipy import stats

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(resid.index, resid, color=SERIES[0], linewidth=0.8)
    axes[0].axhline(0, color=GRAY)
    axes[0].set_title("Residuals over time")
    axes[0].yaxis.set_major_formatter(pct)
    axes[1].scatter(fitted, resid, s=8, color=SERIES[0], alpha=0.5)
    axes[1].axhline(0, color=GRAY)
    axes[1].set_title("Residuals vs fitted")
    axes[1].set_xlabel("fitted excess return")
    (osm, osr), (slope, intercept, _) = stats.probplot(resid, dist="norm")
    axes[2].scatter(osm, osr, s=8, color=SERIES[0])
    axes[2].plot(osm, slope * np.array(osm) + intercept, color=SERIES[7], linewidth=1.5)
    axes[2].set_title("Normal Q-Q")
    axes[2].set_xlabel("theoretical quantile")
    fig.suptitle(f"FF5+MOM residual checks: {asset}", fontweight="bold", y=1.03)
    return _save(fig, name)


def replication_scatter(rep: pd.DataFrame, pub: pd.DataFrame, name: str = "smb_hml_replication"):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, c, color in zip(axes, ["SMB", "HML"], [FACTOR_COLORS["SMB"], FACTOR_COLORS["HML"]]):
        j = pd.concat([rep[c], pub[c]], axis=1, keys=["mine", "pub"]).dropna()
        ax.scatter(j["pub"], j["mine"], s=6, color=color, alpha=0.6)
        lim = [j.min().min(), j.max().max()]
        ax.plot(lim, lim, color=GRAY, linewidth=1)
        ax.set_title(f"{c}: correlation {j.corr().iloc[0, 1]:.4f}, {len(j)} months")
        ax.set_xlabel("published (Ken French)")
        ax.set_ylabel("rebuilt from the 6 portfolios")
        ax.xaxis.set_major_formatter(pct)
        ax.yaxis.set_major_formatter(pct)
    return _save(fig, name)


def factor_by_period(tbl: pd.DataFrame, name: str = "factor_sharpe_by_period"):
    """Bars of annualised Sharpe per factor (rows) for each period (columns)."""
    fig, ax = plt.subplots(figsize=(10, 4.5))
    n = len(tbl.columns)
    width = 0.8 / n
    x = np.arange(len(tbl))
    shades = ["#9dc8f7", "#519ced", "#1757ac"][:n] if n <= 3 else SERIES
    for i, p in enumerate(tbl.columns):
        ax.bar(x + (i - (n - 1) / 2) * width, tbl[p], width * 0.92, color=shades[i], label=p)
    ax.axhline(0, color=GRAY, linewidth=0.8)
    ax.set_xticks(x, tbl.index)
    ax.set_ylabel("annualised Sharpe ratio")
    ax.set_title("Factor premiums by period: value and size faded after 1993")
    ax.legend(ncol=n)
    return _save(fig, name)


# ---------- Stage 2 ----------

def quintile_bars(q: pd.DataFrame, name: str = "quintile_returns", title: str = ""):
    """Annualised mean return per quintile, one small panel per factor."""
    factors = q.index.get_level_values(0).unique()
    cols = 4
    rows = int(np.ceil(len(factors) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(14, 2.9 * rows), sharey=True)
    axes = axes.ravel()
    ramp = ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0e3d7e"]
    for ax, f in zip(axes, factors):
        v = q.loc[f]
        ax.bar(v.index, v.values, color=ramp, edgecolor="white", linewidth=1.5)
        ax.axhline(0, color=GRAY, linewidth=0.8)
        ax.set_title(f, fontsize=10)
        ax.yaxis.set_major_formatter(pct)
    for ax in axes[len(factors):]:
        ax.axis("off")
    fig.suptitle(title or "Annual return by quintile (Q1 = lowest score, Q5 = highest)", fontweight="bold")
    fig.tight_layout()
    return _save(fig, name)


def cumulative(returns: pd.DataFrame, name: str, title: str, log: bool = True, split: str | None = None,
               legend_loc: str = "upper left"):
    fig, ax = plt.subplots(figsize=(10, 5))
    labels = []
    for i, c in enumerate(returns.columns):
        w = wealth(returns[c].dropna())
        color = GRAY if c == "S&P 500" else SERIES[i % len(SERIES)]
        ax.plot(w.index, w, color=color, label=c, linewidth=2.2 if i == 0 else 1.5)
        labels.append((f"${w.iloc[-1]:.2f}", w.index[-1], w.iloc[-1]))
    if log:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:g}"))
        ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"${v:g}" if v in (2, 3, 5) else ""))
    if split:
        ax.axvline(pd.Timestamp(split), color=INK, linewidth=1, linestyle="--")
        ax.annotate(" out of sample", (pd.Timestamp(split), ax.get_ylim()[1]), va="top", fontsize=9, color=MUTED)
    ax.set_title(title)
    ax.set_ylabel("value of $1")
    ax.legend(loc=legend_loc, ncol=2)
    fig.canvas.draw()
    _end_labels(ax, labels)
    return _save(fig, name)


def drawdowns(returns: pd.DataFrame, name: str = "drawdowns", title: str = "Drawdowns"):
    fig, ax = plt.subplots(figsize=(10, 4))
    for i, c in enumerate(returns.columns):
        dd = drawdown(returns[c].dropna())
        color = GRAY if c == "S&P 500" else SERIES[i % len(SERIES)]
        ax.plot(dd.index, dd, color=color, label=f"{c} (max {dd.min():.0%})", linewidth=1.5)
    ax.yaxis.set_major_formatter(pct)
    ax.set_title(title)
    ax.legend(loc="lower left", ncol=2)
    return _save(fig, name)


def monthly_heatmap(r: pd.Series, name: str = "monthly_heatmap", title: str = ""):
    tbl = monthly_table(r)
    tbl.columns = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"][:len(tbl.columns)]
    yearly = (1 + tbl.fillna(0)).prod(axis=1) - 1
    tbl["Year"] = yearly
    lim = np.nanpercentile(np.abs(tbl.iloc[:, :-1].to_numpy()), 95)
    fig, ax = plt.subplots(figsize=(12, 0.42 * len(tbl) + 1.5))
    sns.heatmap(tbl, annot=tbl.map(lambda v: "" if pd.isna(v) else f"{v:.1%}"), fmt="", cmap=DIVERGING,
                center=0, vmin=-lim, vmax=lim, linewidths=2, linecolor="white", cbar=False, ax=ax,
                annot_kws={"size": 7.5})
    ax.axvline(12, color="white", linewidth=6)
    ax.set_ylabel("")
    ax.set_title(title or "Monthly returns")
    return _save(fig, name)


def turnover_chart(turn: pd.DataFrame, name: str = "turnover"):
    fig, ax = plt.subplots(figsize=(10, 4))
    for i, c in enumerate(turn.columns):
        s = turn[c].iloc[1:].rolling(12).mean()
        ax.plot(s.index, s, color=SERIES[i % len(SERIES)], label=f"{c} (avg {turn[c].iloc[1:].mean():.0%})")
    ax.yaxis.set_major_formatter(pct)
    ax.set_ylabel("monthly one-way turnover, 12-month average")
    ax.set_title("How much of the book is traded each month")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4, fontsize=8)
    return _save(fig, name)


def cost_sensitivity(tbl: pd.DataFrame, name: str = "cost_sensitivity"):
    """Sharpe ratio (y) against one-way cost in bps (x), one line per strategy."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, c in enumerate(tbl.columns):
        ax.plot(tbl.index, tbl[c], marker="o", markersize=5, color=SERIES[i % len(SERIES)], label=c)
    ax.axhline(0, color=GRAY, linewidth=0.8)
    ax.set_xlabel("transaction cost per dollar traded (bps, one way)")
    ax.set_ylabel("net Sharpe ratio")
    ax.set_title("Net Sharpe ratio as trading costs rise")
    ax.legend(fontsize=8, ncol=2)
    return _save(fig, name)


def sharpe_compare(tbl: pd.DataFrame, name: str, title: str, colors=None):
    """Horizontal grouped bars: one row per factor, one bar per column (e.g. in vs out of sample)."""
    tbl = tbl.iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 0.5 * len(tbl) * len(tbl.columns) / 1.6 + 1.5))
    n = len(tbl.columns)
    h = 0.8 / n
    y = np.arange(len(tbl))
    colors = colors or ["#84b9f3", "#1757ac", SERIES[1], SERIES[2]]
    for i, c in enumerate(tbl.columns):
        ax.barh(y + (i - (n - 1) / 2) * h, tbl[c], h * 0.92, color=colors[i], label=c)
    ax.axvline(0, color=GRAY, linewidth=0.8)
    ax.set_yticks(y, tbl.index)
    ax.set_xlabel("annualised Sharpe ratio")
    ax.set_title(title)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=len(tbl.columns))
    return _save(fig, name)


def rolling_sharpe(r: pd.DataFrame, window: int = 36, name: str = "rolling_sharpe"):
    fig, ax = plt.subplots(figsize=(10, 4))
    for i, c in enumerate(r.columns):
        s = np.sqrt(12) * r[c].rolling(window).mean() / r[c].rolling(window).std()
        ax.plot(s.index, s, color=SERIES[i % len(SERIES)], label=c)
    ax.axhline(0, color=GRAY, linewidth=0.8)
    ax.set_ylabel(f"{window}-month Sharpe ratio")
    ax.set_title(f"Rolling {window}-month Sharpe ratio")
    ax.legend(ncol=3, fontsize=8)
    return _save(fig, name)


# ---------- extensions ----------

def trial_sharpes(trials: pd.Series, luck_bar: float, highlight: dict[str, float],
                  name: str = "trial_sharpes", title: str = ""):
    """Histogram of every strategy's Sharpe, the best Sharpe expected by luck, and chosen strategies."""
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.hist(trials, bins=np.arange(-0.8, 1.21, 0.1), color="#84b9f3", edgecolor="white", linewidth=2)
    ax.axvline(luck_bar, color=SERIES[7], linewidth=1.8, linestyle="--")
    top = ax.get_ylim()[1]
    ax.annotate(f" best Sharpe expected by luck: {luck_bar:.2f}", (luck_bar, top * 0.97), va="top",
                fontsize=9, color=INK)
    for i, (label, v) in enumerate(highlight.items()):
        ax.axvline(v, ymax=0.35, color=SERIES[i], linewidth=2.5, label=f"{label} ({v:.2f})")
    ax.set_xlabel("annualised Sharpe ratio, net of costs")
    ax.set_ylabel("number of strategies")
    ax.set_title(title)
    ax.legend(loc="upper left", fontsize=8)
    return _save(fig, name)


def sharpe_ci(tbl: pd.DataFrame, name: str = "sharpe_confidence", title: str = ""):
    """Forest plot: Sharpe ratio with its bootstrap 95% interval, one row per strategy."""
    tbl = tbl.iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(tbl) + 1.4))
    y = np.arange(len(tbl))
    ax.hlines(y, tbl["ci_low"], tbl["ci_high"], color="#84b9f3", linewidth=4)
    ax.plot(tbl["sharpe"], y, "o", color="#1757ac", markersize=8, markeredgecolor="white", markeredgewidth=2)
    for yi, (_, row) in zip(y, tbl.iterrows()):
        ax.annotate(f"{row['sharpe']:.2f}  [{row['ci_low']:.2f}, {row['ci_high']:.2f}]",
                    (row["ci_high"], yi), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8)
    ax.axvline(0, color=GRAY, linewidth=0.8)
    ax.set_yticks(y, tbl.index)
    ax.set_xlabel("annualised Sharpe ratio (dot) and bootstrap 95% interval")
    ax.set_xlim(right=tbl["ci_high"].max() + 0.6)
    ax.set_title(title)
    return _save(fig, name)
