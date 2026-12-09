"""Point-in-time fundamentals from SEC EDGAR XBRL company facts (free, 2009 onward).

Each reported value carries the date it was *filed*, so a signal at month t only uses
numbers that were public by t. This removes the look-ahead bias of current-snapshot data.
"""
from __future__ import annotations

import gzip
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from data import DATA, FRENCH, PROCESSED, load_constituents, load_prices, removed_tickers

RAW = DATA / "raw" / "sec"
FUNDAMENTALS = PROCESSED / "fundamentals.parquet"
SHARES = PROCESSED / "shares.parquet"
URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
SEARCH_URL = "https://efts.sec.gov/LATEST/search-index?keysTyped={ticker}"
CIK_MAP = PROCESSED / "cik_map.csv"
HEADERS = {"User-Agent": "StockMarketProjects research script"}

# Annual items from 10-K filings: first tag found wins
TAGS = {
    "net_income": ["NetIncomeLoss", "NetIncomeLossAvailableToCommonStockholdersBasic", "ProfitLoss"],
    "equity": ["StockholdersEquity",
               "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
    "assets": ["Assets"],
    "liabilities": ["Liabilities"],
    "revenue": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
                "SalesRevenueNet", "RevenueFromContractWithCustomerIncludingAssessedTax"],
    "cogs": ["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold"],
    "gross_profit": ["GrossProfit"],
    "operating_income": ["OperatingIncomeLoss",
                         "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
                         "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments"],
}
FLOW_ITEMS = {"net_income", "revenue", "cogs", "gross_profit", "operating_income"}  # need a ~12-month duration
# Firms that re-listed under a new holding company: ticker -> CIK that filed before the change
# (each checked by its EDGAR entity name). Used only for years before the new CIK's first filing.
PREDECESSORS = {"XOM": 34088, "DIS": 1001039, "BLK": 1364742, "CI": 701221, "LIN": 884905,
                "APA": 6769, "AVGO": 1441634, "BG": 1144519, "MRVL": 1058057, "TPL": 97517,
                "VTRS": 1623613, "TKO": 1091907}
SHARE_TAGS = [("dei", "EntityCommonStockSharesOutstanding"),
              ("us-gaap", "CommonStockSharesOutstanding"),
              ("us-gaap", "WeightedAverageNumberOfDilutedSharesOutstanding")]


# ---------- ticker -> CIK and industry ----------

def _session() -> requests.Session:
    s = requests.Session()
    s.headers.update(HEADERS)
    return s


def lookup_cik(ticker: str, session: requests.Session) -> int | None:
    """CIK of a ticker via EDGAR's company search (exact ticker match only)."""
    sec_ticker = ticker.replace("-", ".")
    hits = session.get(SEARCH_URL.format(ticker=sec_ticker), timeout=30).json()["hits"]["hits"]
    for h in hits:
        tickers = h["_source"].get("tickers") or ""
        if sec_ticker in tickers.split(", ") or ticker in tickers.split(", "):
            return int(h["_id"])
    return None


def build_cik_map(force: bool = False) -> pd.DataFrame:
    """CIK for every current member, and for former members that still have Yahoo prices.

    Former members are looked up by today's ticker, so firms that were acquired or renamed
    are not found. That is part of the survivorship gap documented in the report.
    """
    if CIK_MAP.exists() and not force:
        return pd.read_csv(CIK_MAP)
    cur = load_constituents()[["Yahoo_symbol", "CIK"]].rename(columns={"Yahoo_symbol": "ticker", "CIK": "cik"})
    cur["source"] = "current"
    have = set(load_prices("adj_close").columns)
    session, rows = _session(), []
    for t in removed_tickers():
        if t not in have:
            continue
        cik = lookup_cik(t, session)
        rows.append({"ticker": t, "cik": cik, "source": "former"})
        time.sleep(0.15)
    out = pd.concat([cur, pd.DataFrame(rows)], ignore_index=True)
    out = out.dropna(subset=["cik"]).astype({"cik": int})
    out.to_csv(CIK_MAP, index=False)
    return out


def all_ciks() -> list[int]:
    return sorted(set(build_cik_map()["cik"]) | set(PREDECESSORS.values()))


def download_sic(force: bool = False) -> pd.DataFrame:
    """SIC industry code of every company, from EDGAR submissions."""
    path = PROCESSED / "sic.csv"
    if path.exists() and not force:
        return pd.read_csv(path)
    session, rows = _session(), []
    for cik in all_ciks():
        r = session.get(SUBMISSIONS_URL.format(cik=cik), timeout=60)
        if r.status_code == 200:
            d = r.json()
            rows.append({"cik": cik, "sic": d.get("sic"), "sic_description": d.get("sicDescription"),
                         "name": d.get("name")})
        time.sleep(0.12)
    out = pd.DataFrame(rows)
    out["sic"] = pd.to_numeric(out["sic"], errors="coerce")
    out.to_csv(path, index=False)
    return out


def ff12_industry(sic: pd.Series) -> pd.Series:
    """Fama-French 12 industries from SIC codes, using Ken French's Siccodes12 definition."""
    ranges, name = [], None
    for line in (FRENCH / "Siccodes12.txt").read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0].isdigit() and len(parts) > 1 and "-" not in parts[0]:
            name = parts[1]
        elif "-" in parts[0]:
            lo, hi = map(int, parts[0].split("-"))
            ranges.append((lo, hi, name))

    def one(x):
        if pd.isna(x):
            return np.nan
        for lo, hi, n in ranges:
            if lo <= x <= hi:
                return n
        return "Other"

    return sic.map(one)


# ---------- download ----------

def download_companyfacts(force: bool = False, pause: float = 0.12) -> list[int]:
    """Save one gzipped JSON per company. Stays under SEC's 10 requests/second limit."""
    RAW.mkdir(parents=True, exist_ok=True)
    session = _session()
    failed = []
    for cik in all_ciks():
        path = RAW / f"{cik}.json.gz"
        if path.exists() and not force:
            continue
        for attempt in range(3):
            resp = session.get(URL.format(cik=cik), timeout=60)
            if resp.status_code == 200:
                path.write_bytes(gzip.compress(resp.content))
                break
            time.sleep(2 * (attempt + 1))
        else:
            failed.append(cik)
        time.sleep(pause)
    return failed


def load_companyfacts(cik: int) -> dict:
    with gzip.open(RAW / f"{cik}.json.gz") as f:
        return json.load(f)


# ---------- extraction ----------

def _facts(cf: dict, taxonomy: str, tag: str, unit: str = "USD") -> pd.DataFrame:
    try:
        rows = cf["facts"][taxonomy][tag]["units"][unit]
    except KeyError:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    for c in ("start", "end", "filed"):
        if c in df:
            df[c] = pd.to_datetime(df[c])
    return df


def annual_item(cf: dict, item: str) -> pd.DataFrame:
    """Fiscal-year values from 10-K filings, keeping the FIRST filed value per year-end.

    All candidate tags are pooled (firms switch tags over time). Later restatements are
    ignored on purpose: the backtest should only know what was published at the time.
    """
    parts = []
    for priority, tag in enumerate(TAGS[item]):
        df = _facts(cf, "us-gaap", tag)
        if df.empty or "form" not in df:
            continue
        df = df[df["form"].str.startswith("10-K")]
        if item in FLOW_ITEMS:
            if "start" not in df:
                continue
            days = (df["end"] - df["start"]).dt.days
            df = df[(days > 340) & (days < 390)]
        parts.append(df.assign(priority=priority))
    if not parts:
        return pd.DataFrame({"end": pd.Series(dtype="datetime64[us]"),
                             "filed": pd.Series(dtype="datetime64[us]"), item: pd.Series(dtype=float)})
    df = pd.concat(parts).sort_values(["filed", "priority"]).drop_duplicates("end", keep="first")
    return df[["end", "filed", "val"]].rename(columns={"val": item})


def company_fundamentals(cik: int) -> pd.DataFrame:
    """One row per fiscal year-end: all items, the date they became public, and asset growth."""
    cf = load_companyfacts(cik)
    out = None
    for item in TAGS:
        df = annual_item(cf, item).rename(columns={"filed": f"filed_{item}"})
        out = df if out is None else out.merge(df, on="end", how="outer")
    filed_cols = [f"filed_{i}" for i in TAGS]
    out[filed_cols] = out[filed_cols].apply(pd.to_datetime)
    # public date = the 10-K filing (earliest item). An item first filed >100 days later
    # (a later restatement or tag change) was not known then, so it is dropped.
    out["filed"] = out[filed_cols].min(axis=1)
    for item in TAGS:
        late = out[f"filed_{item}"] > out["filed"] + pd.Timedelta(days=100)
        out.loc[late, item] = np.nan
    out = out.drop(columns=filed_cols)
    out = out.sort_values("end").reset_index(drop=True)
    if out.empty:
        return out
    # fill gross profit from revenue - cost of revenue when not reported directly
    out["gross_profit"] = out["gross_profit"].fillna(out["revenue"] - out["cogs"])
    # liabilities fallback: assets - equity
    out["liabilities"] = out["liabilities"].fillna(out["assets"] - out["equity"])
    # asset growth vs the fiscal year ending ~12 months earlier
    prev = out[["end", "assets"]].copy()
    prev["end"] = prev["end"] + pd.DateOffset(years=1)
    out = pd.merge_asof(out, prev.rename(columns={"assets": "assets_prev"}).sort_values("end"),
                        on="end", tolerance=pd.Timedelta(days=45), direction="nearest")
    out["asset_growth"] = out["assets"] / out["assets_prev"] - 1
    out["cik"] = cik
    return out.drop(columns=["assets_prev"])


def company_shares(cik: int) -> pd.DataFrame:
    """Shares outstanding as reported in 10-K and 10-Q filings, with the filing date.

    Sources are pooled in priority order (cover page first). Multi-class firms report one
    cover-page value per class; values from the same filing and date are summed.
    """
    cf = load_companyfacts(cik)
    parts = []
    for priority, (taxonomy, tag) in enumerate(SHARE_TAGS):
        df = _facts(cf, taxonomy, tag, unit="shares")
        if df.empty or "form" not in df:
            continue
        df = df[df["form"].str.match(r"10-[KQ]")]
        if df.empty:
            continue
        if "start" in df:  # duration facts (weighted averages): keep the shortest period per date
            df = df.sort_values("start").groupby(["accn", "end"]).tail(1)
        df = (df.drop_duplicates(["accn", "end", "val"])
                .groupby(["accn", "end"], as_index=False).agg(val=("val", "sum"), filed=("filed", "first")))
        # one count per filing: the most recent date it reports (not prior-year comparatives)
        df = df.sort_values("end").groupby("accn").tail(1)
        parts.append(df.assign(priority=priority, source=tag))
    if not parts:
        return pd.DataFrame(columns=["end", "filed", "shares", "source", "cik"])
    df = pd.concat(parts).sort_values(["priority", "filed"])
    # per filing, keep the highest-priority source; then one value per date (first filed)
    df = df.drop_duplicates("accn", keep="first").sort_values("filed").drop_duplicates("end", keep="first")
    df = df[["end", "filed", "val", "source"]].rename(columns={"val": "shares"})
    df["cik"] = cik
    return df


def build_fundamentals() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extract and save the fundamentals and share-count tables for every company."""
    PROCESSED.mkdir(parents=True, exist_ok=True)
    ciks = [c for c in all_ciks() if (RAW / f"{c}.json.gz").exists()]
    fund = pd.concat([company_fundamentals(c) for c in ciks], ignore_index=True)
    shares = pd.concat([company_shares(c) for c in ciks], ignore_index=True)
    fund.to_parquet(FUNDAMENTALS)
    shares.to_parquet(SHARES)
    return fund, shares


def load_fundamentals() -> tuple[pd.DataFrame, pd.DataFrame]:
    return pd.read_parquet(FUNDAMENTALS), pd.read_parquet(SHARES)


if __name__ == "__main__":
    build_cik_map()
    download_sic()
    print("failed:", download_companyfacts())
    f, s = build_fundamentals()
    print(f.shape, s.shape)
