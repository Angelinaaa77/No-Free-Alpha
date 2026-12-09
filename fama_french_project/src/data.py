"""Download and load all data: Ken French factors and portfolios, Yahoo Finance prices."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FRENCH = DATA / "french"
PRICES = DATA / "prices"
PROCESSED = DATA / "processed"
OUTPUTS = ROOT / "outputs"
CONSTITUENTS = DATA / "constituents.csv"
# Point-in-time S&P 500 member lists since 1996 (github.com/fja05680/sp500)
MEMBERSHIP = DATA / "sp500_membership.csv"
MEMBERSHIP_START = "2009-01-01"

PRICE_START, PRICE_END = "1999-01-01", "2026-12-01"  # yfinance end date is exclusive
BENCHMARK = "SPY"  # S&P 500 total return proxy (Adj Close includes dividends)

# 10 stocks from the CAPM project, one per sector
CAPM_STOCKS = ["AAPL", "JPM", "AMZN", "XOM", "CAT", "JNJ", "PG", "NEE", "AMT", "GOOG"]

# Ken French Data Library datasets: name -> table index of monthly value-weighted returns
FRENCH_SETS = {
    "F-F_Research_Data_Factors": 0,
    "F-F_Research_Data_5_Factors_2x3": 0,
    "F-F_Momentum_Factor": 0,
    "6_Portfolios_2x3": 0,
    "25_Portfolios_5x5": 0,
    "10_Industry_Portfolios": 0,
    # characteristic sorts, used as a survivorship-free check in Stage 2
    "Portfolios_Formed_on_BE-ME": 0,
    "Portfolios_Formed_on_E-P": 0,
    "Portfolios_Formed_on_OP": 0,
    "Portfolios_Formed_on_INV": 0,
    "Portfolios_Formed_on_VAR": 0,
    "10_Portfolios_Prior_12_2": 0,
}


# ---------- Ken French Data Library ----------

def download_french(force: bool = False) -> None:
    """Save each French dataset as a monthly CSV in percent, as published."""
    import pandas_datareader.data as web

    FRENCH.mkdir(parents=True, exist_ok=True)
    for name, table in FRENCH_SETS.items():
        path = FRENCH / f"{name}.csv"
        if path.exists() and not force:
            continue
        df = web.DataReader(name, "famafrench", start="1926-01-01")[table]
        df.index = df.index.to_timestamp(how="end").normalize()
        df.index.name = "Date"
        df.to_csv(path)


def load_french(name: str) -> pd.DataFrame:
    """Monthly returns in decimals (French publishes percent). -99.99 means missing."""
    df = pd.read_csv(FRENCH / f"{name}.csv", index_col=0, parse_dates=True)
    df = df.where(df > -99.99) / 100
    df.columns = [c.strip() for c in df.columns]
    return df


def load_factors(start: str = "1963-07-01", end: str | None = None) -> pd.DataFrame:
    """Mkt-RF, SMB, HML, RMW, CMA, Mom and RF on one monthly index."""
    ff5 = load_french("F-F_Research_Data_5_Factors_2x3")
    mom = load_french("F-F_Momentum_Factor").rename(columns={"Mom": "MOM"})
    f = ff5.join(mom, how="inner").rename(columns={"Mkt-RF": "MKT"})
    return f.loc[start:end, ["MKT", "SMB", "HML", "RMW", "CMA", "MOM", "RF"]]


DAILY_FACTORS = FRENCH / "daily_factors.csv"


def download_daily_factors(force: bool = False) -> None:
    """Daily FF5 + momentum factors in percent, as published (for realized variance)."""
    import pandas_datareader.data as web

    if DAILY_FACTORS.exists() and not force:
        return
    ff5 = web.DataReader("F-F_Research_Data_5_Factors_2x3_daily", "famafrench", start="1963-07-01")[0]
    mom = web.DataReader("F-F_Momentum_Factor_daily", "famafrench", start="1963-07-01")[0]
    df = ff5.join(mom, how="inner")
    df.index.name = "Date"
    df.to_csv(DAILY_FACTORS)


def load_daily_factors() -> pd.DataFrame:
    """Daily MKT, SMB, HML, RMW, CMA, MOM and RF in decimals."""
    df = pd.read_csv(DAILY_FACTORS, index_col=0, parse_dates=True)
    df.columns = [c.strip() for c in df.columns]
    df = df.where(df > -99.99) / 100
    return df.rename(columns={"Mkt-RF": "MKT", "Mom": "MOM"})[["MKT", "SMB", "HML", "RMW", "CMA", "MOM", "RF"]]


def load_ff3_factors() -> pd.DataFrame:
    """The three-factor file (its SMB uses only the size/book-to-market sort)."""
    return load_french("F-F_Research_Data_Factors").rename(columns={"Mkt-RF": "MKT"})


# ---------- Yahoo Finance prices ----------

def load_constituents() -> pd.DataFrame:
    """Current S&P 500 members with GICS sector and SEC CIK."""
    return pd.read_csv(CONSTITUENTS)


def load_membership() -> pd.DataFrame:
    """Rows = dates the member list changed; 'tickers' = comma-separated members (Yahoo format)."""
    h = pd.read_csv(MEMBERSHIP, parse_dates=["date"])
    h["tickers"] = h["tickers"].str.replace(".", "-", regex=False)
    return h


def removed_tickers(start: str = MEMBERSHIP_START) -> list[str]:
    """Tickers that were in the index at some point since `start` but are not members today."""
    h = load_membership()
    h = h[h["date"] >= start]
    ever = {t for s in h["tickers"] for t in s.split(",")}
    return sorted(ever - set(load_constituents()["Yahoo_symbol"]))


def download_prices(force: bool = False) -> None:
    """Daily prices for current S&P 500 members, former members since 2009, and SPY.

    Saves adjusted close (total return), split-adjusted close and split ratios.
    """
    import yfinance as yf

    files = {k: PRICES / f"{k}.parquet" for k in ("adj_close", "close", "splits")}
    if all(p.exists() for p in files.values()) and not force:
        return
    tickers = load_constituents()["Yahoo_symbol"].tolist() + removed_tickers() + [BENCHMARK]
    raw = yf.download(tickers, start=PRICE_START, end=PRICE_END, auto_adjust=False,
                      actions=True, progress=False, threads=True, group_by="column")
    PRICES.mkdir(parents=True, exist_ok=True)
    fields = {"adj_close": "Adj Close", "close": "Close", "splits": "Stock Splits"}
    for key, field in fields.items():
        df = raw[field].sort_index().dropna(how="all", axis=1)
        df.index = pd.to_datetime(df.index).tz_localize(None)
        df.index.name = "Date"
        df.astype("float32").to_parquet(files[key])


def retry_missing_prices() -> list[str]:
    """Re-request tickers Yahoo did not return (often a temporary rate limit) and merge them in."""
    import yfinance as yf

    have = pd.read_parquet(PRICES / "adj_close.parquet").columns
    wanted = load_constituents()["Yahoo_symbol"].tolist() + removed_tickers() + [BENCHMARK]
    missing = [t for t in wanted if t not in have]
    if not missing:
        return []
    raw = yf.download(missing, start=PRICE_START, end=PRICE_END, auto_adjust=False,
                      actions=True, progress=False, threads=False, group_by="column")
    fields = {"adj_close": "Adj Close", "close": "Close", "splits": "Stock Splits"}
    got = []
    for key, field in fields.items():
        if field not in raw.columns.get_level_values(0):
            continue
        new = raw[field].dropna(how="all", axis=1)
        new.index = pd.to_datetime(new.index).tz_localize(None)
        old = pd.read_parquet(PRICES / f"{key}.parquet")
        merged = old.join(new.astype("float32"), how="left")
        merged.index.name = "Date"
        merged.to_parquet(PRICES / f"{key}.parquet")
        if key == "adj_close":
            got = list(new.columns)
    return got


def load_prices(field: str = "adj_close") -> pd.DataFrame:
    df = pd.read_parquet(PRICES / f"{field}.parquet").astype("float64")
    return df.where(df > 0) if field in ("adj_close", "close") else df


def monthly_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Month-end to month-end simple returns. A month with no last price stays missing."""
    me = prices.resample("ME").last()
    ret = me.pct_change(fill_method=None)
    return ret.iloc[1:]


def stock_excess_returns(tickers: list[str], rf: pd.Series) -> pd.DataFrame:
    """Monthly excess returns for a list of tickers, aligned with French month-ends."""
    ret = monthly_returns(load_prices("adj_close")[tickers])
    return ret.sub(rf, axis=0).dropna(how="all")


if __name__ == "__main__":
    download_french()
    download_daily_factors()
    download_prices()
    print("done")
