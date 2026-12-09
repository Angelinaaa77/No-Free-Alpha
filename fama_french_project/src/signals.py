"""Stage 2: monthly stock-level factor signals for a point-in-time S&P 500 universe.

Every signal at month-end t uses only prices up to t and filings public by t.
Returns are measured over the following month (t+1).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from data import BENCHMARK, load_constituents, load_membership, load_prices
from sec import PREDECESSORS, build_cik_map, ff12_industry, load_fundamentals

STALE_MONTHS = 15        # ignore a 10-K older than this (annual data refreshes every 12 months)
MIN_PRICE_COVERAGE = 0.9  # former member kept only if Yahoo has prices for 90% of its member months

# name -> (column in the panel, +1 if high is good / -1 if low is good)
BASE_FACTORS = {
    "Momentum": ("mom", 1),            # 12-1 month return
    "Low volatility": ("vol", -1),     # 1-year daily volatility
    "Value (B/M)": ("bm", 1),          # book equity / market cap
    "Earnings yield": ("ey", 1),       # net income / market cap
    "Profitability": ("opa", 1),       # operating income / total assets
    "ROE": ("roe", 1),                 # net income / book equity
    "Low debt-to-equity": ("de", -1),  # total liabilities / book equity
    "Low investment": ("ag", -1),      # total asset growth
}
COMPOSITES = {
    "Value": ["Value (B/M)", "Earnings yield"],
    "Quality": ["Profitability", "ROE", "Low debt-to-equity"],
    "Blend": ["Value", "Momentum", "Quality", "Low volatility"],
}


# ---------- universe ----------

def ticker_map() -> pd.DataFrame:
    """Every company in the study: ticker -> CIK, FF12 industry, current/former member.

    One ticker per company (drops a second share class such as GOOG next to GOOGL).
    """
    from data import PROCESSED

    m = build_cik_map()
    sic = pd.read_csv(PROCESSED / "sic.csv")[["cik", "sic"]]
    m = m.merge(sic, on="cik", how="left")
    m["sector"] = ff12_industry(m["sic"])
    m = m.drop_duplicates("cik", keep="first")  # current rows come first
    added = load_constituents().set_index("Yahoo_symbol")["Date added"]
    m["date_added"] = pd.to_datetime(m["ticker"].map(added), errors="coerce")
    return m.set_index("ticker")


def membership(dates: pd.DatetimeIndex, tm: pd.DataFrame, prices_me: pd.DataFrame) -> pd.DataFrame:
    """Boolean (date x ticker): was the stock in the S&P 500 at month-end t?

    - current members: from the date they were added (Wikipedia 'Date added')
    - former members: whenever they appear in the point-in-time member list, and only if
      Yahoo has prices for >= 90% of those months (screens out reused tickers)
    """
    h = load_membership().set_index("date")["tickers"]
    lists = h.reindex(h.index.union(dates)).ffill().reindex(dates)
    out = pd.DataFrame(False, index=dates, columns=tm.index)
    for t, row in tm.iterrows():
        if row["source"] == "current":
            if pd.notna(row["date_added"]):
                out[t] = dates >= row["date_added"]
        else:
            inside = lists.str.split(",").map(lambda xs, t=t: t in xs).to_numpy(dtype=bool)
            if t in prices_me and inside.any():
                cov = prices_me.loc[inside, t].notna().mean()
                out[t] = inside if cov >= MIN_PRICE_COVERAGE else False
    return out


# ---------- market cap helpers ----------

def split_factor_after(splits: pd.DataFrame) -> pd.DataFrame:
    """F(d) = product of all split ratios after date d.

    Yahoo's Close is adjusted for every later split, so shares reported at date d must be
    multiplied by F(d) to be on the same basis: market cap = Close_t x shares_d x F(d).
    """
    logs = np.log(splits.where(splits > 0, 1.0).fillna(1.0))
    after = logs.sum() - logs.cumsum()
    return np.exp(after)


def clean_shares(s: pd.DataFrame) -> pd.DataFrame:
    """Drop misreported share counts (zeros, unit errors like thousands vs units).

    A filing is kept if its split-adjusted count is within 0.5x-2x of the median of the
    previous 4 filings. Only earlier filings are used, so the filter has no look-ahead.
    """
    s = s.sort_values("filed")
    v = s["shares_adj"].where(s["shares_adj"] > 0)
    ref = v.rolling(4, min_periods=1).median().shift(1)
    ok = v.notna() & (ref.isna() | (v / ref).between(0.5, 2))
    return s[ok]


def _asof(left_dates, right: pd.DataFrame, on: str) -> pd.DataFrame:
    left = pd.DataFrame({"date": pd.DatetimeIndex(left_dates).as_unit("ns")})
    right = right.sort_values(on).copy()
    for c in right.columns:
        if pd.api.types.is_datetime64_any_dtype(right[c]):
            right[c] = right[c].dt.as_unit("ns")
    return pd.merge_asof(left, right, left_on="date", right_on=on, direction="backward")


def _with_predecessor(df: pd.DataFrame, t: str, cik: int) -> pd.DataFrame:
    """Company rows, plus its predecessor's rows filed before the new CIK's first filing."""
    own = df[df["cik"] == cik]
    if t not in PREDECESSORS:
        return own
    first = own["filed"].min() if not own.empty else pd.Timestamp.max
    old = df[(df["cik"] == PREDECESSORS[t]) & (df["filed"] < first)]
    return pd.concat([old, own])


# ---------- panel ----------

def build_panel() -> pd.DataFrame:
    """Long panel indexed by (date, ticker): next-month return, raw signals, membership flags."""
    tm = ticker_map()
    adj_all = load_prices("adj_close")
    tickers = [t for t in tm.index if t in adj_all.columns]
    tm = tm.loc[tickers]
    adj, close = adj_all[tickers], load_prices("close")[tickers]

    me_adj = adj.resample("ME").last()
    me_close = close.resample("ME").last()
    # a month-end price only counts if the stock traded in that month (no stale carry-over)
    traded = adj.notna().resample("ME").sum() > 0
    me_adj, me_close = me_adj.where(traded), me_close.where(traded)
    ret = me_adj.pct_change(fill_method=None)
    dates = me_adj.index

    # price signals
    mom = me_adj.shift(1) / me_adj.shift(12) - 1
    daily = adj.pct_change(fill_method=None)
    vol = daily.rolling(252, min_periods=200).std().resample("ME").last() * np.sqrt(252)
    mkt = adj_all[BENCHMARK].pct_change(fill_method=None)
    beta = (daily.rolling(252, min_periods=200).cov(mkt)
            .div(mkt.rolling(252, min_periods=200).var(), axis=0).resample("ME").last())
    member = membership(dates, tm, me_adj)
    current = pd.DataFrame(np.broadcast_to((tm["source"] == "current").to_numpy(), member.shape),
                           index=dates, columns=tickers)

    frames = {"ret_next": ret.shift(-1), "mom": mom, "vol": vol, "beta": beta, "close": me_close,
              "member": member, "current": current}
    panel = pd.concat({k: v.reindex(columns=tickers).stack(future_stack=True) for k, v in frames.items()},
                      axis=1)
    panel.index.names = ["date", "ticker"]

    # point-in-time fundamentals and split-adjusted share counts
    fund, shares = load_fundamentals()
    F = split_factor_after(load_prices("splits").reindex(columns=tickers))
    fund_rows, share_rows = [], []
    for t in tickers:
        cik = tm.loc[t, "cik"]
        f = _with_predecessor(fund, t, cik).dropna(subset=["filed"])
        if not f.empty:
            a = _asof(dates, f, "filed")
            a = a[(a["date"] - a["end"]).dt.days <= STALE_MONTHS * 31]
            a["ticker"] = t
            fund_rows.append(a)
        s = _with_predecessor(shares, t, cik).dropna(subset=["filed"]).copy()
        if not s.empty:
            fac = F[t].reindex(s["end"], method="ffill").fillna(F[t].iloc[0]).to_numpy()
            s["shares_adj"] = s["shares"].to_numpy() * fac
            s = clean_shares(s)
            a = _asof(dates, s[["filed", "end", "shares_adj"]], "filed")
            a = a[(a["date"] - a["end"]).dt.days <= 400]
            a["ticker"] = t
            share_rows.append(a[["date", "ticker", "shares_adj"]])
    fcols = ["net_income", "equity", "assets", "liabilities", "operating_income", "asset_growth"]
    panel = (panel.join(pd.concat(fund_rows).set_index(["date", "ticker"])[fcols])
                  .join(pd.concat(share_rows).set_index(["date", "ticker"])))

    # fundamental signals
    p = panel
    p["mcap"] = p["close"] * p["shares_adj"]
    be = p["equity"].where(p["equity"] > 0)
    p["bm"] = be / p["mcap"]
    p["ey"] = p["net_income"] / p["mcap"]
    p["opa"] = p["operating_income"] / p["assets"]
    p["roe"] = p["net_income"] / be
    # negative book equity = most levered firm (ranked last on low debt-to-equity)
    p["de"] = (p["liabilities"] / be).where(p["equity"] > 0, np.inf).where(p["equity"].notna())
    p["ag"] = p["asset_growth"]
    p = p.join(tm[["sector"]], on="ticker")
    return p[p["close"].notna()]


def universe(panel: pd.DataFrame, kind: str = "pit") -> pd.DataFrame:
    """'pit' = members at month-end t (current and former); 'naive' = today's members, all dates."""
    if kind == "pit":
        return panel[panel["member"].astype(bool)]
    if kind == "naive":
        return panel[panel["current"].astype(bool)]
    raise ValueError(kind)


# ---------- scores ----------

def rank_score(panel: pd.DataFrame, col: str, sign: int, by_sector: bool = False) -> pd.Series:
    """Cross-sectional percentile rank in [-0.5, 0.5]; higher = more attractive."""
    x = panel[col]
    if col == "de":  # keep negative-equity firms, ranked as the most levered
        x = x.replace(np.inf, 1e12)
    x = sign * x.replace([np.inf, -np.inf], np.nan)
    keys = [panel.index.get_level_values("date")] + ([panel["sector"]] if by_sector else [])
    return x.groupby(keys).rank(pct=True) - 0.5


def all_scores(panel: pd.DataFrame, by_sector: bool = False) -> pd.DataFrame:
    """Scores for the 8 base factors and the 3 composites.

    A composite is the average of its parts' scores (needs at least half of them),
    re-ranked so every score has the same scale.
    """
    s = pd.DataFrame({name: rank_score(panel, col, sign, by_sector)
                      for name, (col, sign) in BASE_FACTORS.items()})
    keys = [panel.index.get_level_values("date")] + ([panel["sector"]] if by_sector else [])
    for name, parts in COMPOSITES.items():
        avg = s[parts].mean(axis=1).where(s[parts].notna().sum(axis=1) >= len(parts) / 2)
        s[name] = avg.groupby(keys).rank(pct=True) - 0.5
    return s


def benchmark_returns() -> pd.Series:
    """Monthly S&P 500 total return (SPY)."""
    px = load_prices("adj_close")[BENCHMARK].resample("ME").last()
    return px.pct_change(fill_method=None).rename("S&P 500")
