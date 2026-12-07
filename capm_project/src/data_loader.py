"""Download, save and load prices and the risk-free rate; compute (excess) returns."""
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"


# ---------------------------------------------------------------- download (online)
def download_stock_prices(tickers, start_date, end_date):
    """Download adjusted close prices for a list of tickers."""
    import yfinance as yf
    stock_data = yf.download(tickers, start=start_date, end=end_date)['Close']
    return stock_data


def download_market_prices(market_ticker, start_date, end_date):
    """Download adjusted close prices for the market index."""
    import yfinance as yf
    market_data = yf.download(market_ticker, start=start_date, end=end_date)['Close']
    return market_data


def download_risk_free_rate(start_date, end_date):
    """Download 3-Month Treasury Bill rate from FRED."""
    import pandas_datareader.data as web
    rf_data = web.DataReader('DGS3MO', 'fred', start_date, end_date)
    return rf_data


# ---------------------------------------------------------------- save / load (offline)
def save_raw_data(stock_data, market_data, rf_data, data_dir=DATA_DIR):
    """Save downloaded data so later runs are reproducible without the internet."""
    stock_data.to_csv(data_dir / 'stock_prices.csv')
    market_data.to_csv(data_dir / 'market_prices.csv')
    rf_data.to_csv(data_dir / 'risk_free_rate.csv')


def load_raw_data(data_dir=DATA_DIR):
    """Load the saved stock prices, market prices and risk-free rate."""
    stock_data = pd.read_csv(data_dir / 'stock_prices.csv', index_col=0, parse_dates=True)
    market_data = pd.read_csv(data_dir / 'market_prices.csv', index_col=0, parse_dates=True)
    rf_data = pd.read_csv(data_dir / 'risk_free_rate.csv', index_col=0, parse_dates=True)
    return stock_data, market_data, rf_data


def combine_prices(stock_data, market_data):
    """Stock prices plus the market index as a column named 'SPX'."""
    prices = stock_data.copy()
    prices['SPX'] = market_data.squeeze()
    return prices


# ---------------------------------------------------------------- returns
def compute_returns(prices):
    """Compute daily simple returns from price DataFrame."""
    returns = prices.pct_change().dropna()
    return returns


def compute_daily_rf(rf_data, returns_index):
    """Convert annualized FRED rate to daily decimal and align with returns dates."""
    rf_daily = rf_data['DGS3MO'] / 100 / 252
    rf_daily = rf_daily.reindex(returns_index).ffill().dropna()
    return rf_daily


def compute_excess_returns(returns, rf_daily):
    """Subtract daily risk-free rate from all return columns."""
    excess_returns = returns.subtract(rf_daily, axis=0)
    excess_stock = excess_returns.drop(columns='SPX')
    excess_market = excess_returns['SPX']
    return excess_stock, excess_market


def sanity_check(stock_data, market_data):
    """Print basic data quality checks."""
    print(f"Stock data shape: {stock_data.shape}")
    print(f"Market data shape: {market_data.shape}")
    print(f"Date range: {stock_data.index[0]} to {stock_data.index[-1]}")
    print(f"\nMissing values per stock:")
    print(stock_data.isnull().sum())
