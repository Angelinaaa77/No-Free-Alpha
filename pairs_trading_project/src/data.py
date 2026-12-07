"""Data acquisition and loading for the pairs trading study."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
PRICES_FILE = DATA_DIR / "sp500_prices_2000_2025.csv"
CONSTITUENTS_FILE = DATA_DIR / "constituents.csv"

START, END = "2000-01-01", "2026-01-01"  # yfinance end date is exclusive


def download_prices(tickers: list[str], start: str = START, end: str = END) -> pd.DataFrame:
    """Download adjusted daily closes from Yahoo Finance (one column per ticker)."""
    import yfinance as yf

    raw = yf.download(tickers, start=start, end=end, auto_adjust=True,
                      progress=False, threads=True, group_by="column")
    prices = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
    prices = prices.dropna(how="all").sort_index()
    prices.index.name = "Date"
    return prices


def build_price_file(force: bool = False) -> Path:
    """Create the cached price snapshot. Refuses to overwrite unless force=True."""
    if PRICES_FILE.exists() and not force:
        return PRICES_FILE
    tickers = load_constituents()["Yahoo_symbol"].tolist()
    prices = download_prices(tickers)
    prices.round(6).to_csv(PRICES_FILE)
    return PRICES_FILE


def load_constituents() -> pd.DataFrame:
    return pd.read_csv(CONSTITUENTS_FILE)


def load_prices() -> pd.DataFrame:
    """Load cached prices; non-positive values are treated as missing."""
    prices = pd.read_csv(PRICES_FILE, index_col=0, parse_dates=True)
    return prices.where(prices > 0)


def sub_industry_map() -> pd.Series:
    """Map Yahoo ticker to GICS Sub-Industry."""
    c = load_constituents()
    return c.set_index("Yahoo_symbol")["GICS Sub-Industry"]
