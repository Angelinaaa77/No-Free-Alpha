# Fama-French Multi-Factor Model and New Factor Ideas

Two stages, following the project guide:

1. **Replication:** fit CAPM, Fama-French 3, Carhart and Fama-French 5 to US portfolio and stock returns, 1963-2026, and test how well each explains them.
2. **New factors:** build 8 stock factors for the S&P 500 from prices and SEC filings, blend them into scores and backtest long-short portfolios, 2011-2026, net of costs and free of look-ahead and survivorship bias.
3. **Research extensions:** residual (factor-hedged) signals, volatility-managed factors, and a multiple-testing check (bootstrap, t > 3 hurdle, Deflated Sharpe Ratio) over every strategy tried.

## Results

| Stage 1: model fit, 25 size × value portfolios | CAPM | FF3 | Carhart | FF5 | FF5 + MOM |
|---|---|---|---|---|---|
| Average R² | 0.73 | 0.91 | 0.91 | 0.92 | **0.92** |
| Mean abs alpha, %/yr | 2.33 | 1.07 | 0.99 | 1.09 | **0.99** |
| Significant alphas (of 25) | 9 | 6 | 6 | 7 | **5** |

- **SMB and HML do the heavy lifting** (R² 0.73 → 0.91). RMW, CMA and MOM add about 0.01.
- **No model passes the GRS test** on the 25 portfolios; small growth stocks stay mispriced (−3%/yr under FF5).
- **SMB and HML rebuilt from the 6 Fama-French portfolios match the published factors** (correlation 1.000).

| Stage 2: long-short, beta-neutral, net of 10 bps (Jan 2011 - Oct 2026) | Return %/yr | Sharpe | In sample | Out of sample | Max DD | Turnover/month |
|---|---|---|---|---|---|---|
| **Defensive Quality** (low vol + ROE + profitability) | 4.3 | **0.40** | 0.93 | **0.13** | −30% | 8% |
| Blend (value + momentum + quality + low vol) | 2.3 | 0.24 | 0.33 | 0.20 | −24% | 20% |
| Momentum | −0.5 | 0.03 | −0.06 | 0.10 | −36% | 27% |
| Value | −2.0 | −0.09 | −0.58 | 0.15 | −56% | 11% |
| *S&P 500 (long only, for reference)* | 14.0 | 0.90 | | | −24% | |

- **Defensive Quality was picked on 2011-2018 only.** Its Sharpe fell from 0.93 to 0.13 afterwards.
- **Mostly known risk:** FF5 + MOM alpha 2.0%/yr, t = 1.1; RMW beta 0.94.
- **Robust across industries and costs:** positive in all 10 sectors; Sharpe still 0.27 at 50 bps.
- **Long-only top 20%:** Sharpe 0.88 vs 0.90 for the S&P 500, with a smaller drawdown (−20% vs −24%).
- **Data design mattered most:**
  - today's S&P 500 members earned **17.5%/yr** vs **13.6%** for the real point-in-time index;
  - on that biased universe Defensive Quality has Sharpe −0.08;
  - without beta hedging it has Sharpe −0.15.

| Extensions (2011-2026, net) | Sharpe | 95% interval | Out of sample | Max DD | Deflated Sharpe |
|---|---|---|---|---|---|
| Defensive Quality | 0.40 | −0.06 to 0.89 | 0.13 | −30% | 0.21 |
| Residual Defensive Quality | 0.44 | −0.03 to 0.94 | 0.25 | −19% | 0.25 |
| **Defensive Quality, vol-managed** | **0.70** | **0.20 to 1.17** | 0.12 | **−12%** | **0.66** |
| Residual Defensive Quality, vol-managed | 0.66 | 0.16 to 1.09 | **0.44** | −11% | 0.59 |

- **Volatility management** (Moreira-Muir) replicates on 60 years of Ken French data for momentum (Sharpe 0.49 → 0.97, alpha t = 5.6) and profitability (t = 3.2), and lifts Defensive Quality's Sharpe to 0.70.
- **Residual signals** (ranking on returns FF3 cannot explain) give a cleaner factor: higher alpha t, shallower drawdown, better out of sample. Residual momentum fails.
- **Multiple testing:** across all **53 strategies** tried, the best Sharpe expected by luck is **0.61**.
  - The in-sample pick sat right at the luck bar (DSR 0.49), which explains its out-of-sample decay.
  - No strategy clears DSR > 0.95 or t > 3.

Full write-up, with all the theory, both stages, the extensions and answers to the guide's eight questions: [reports/final_report.md](reports/final_report.md).

## Data

| Source | What | How it is fetched |
|---|---|---|
| [Ken French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) | monthly and daily factors, 6 / 25 size × B/M portfolios, 10 industries, decile sorts, SIC → 12-industry map | `pandas-datareader`, `src/data.py` |
| Yahoo Finance | daily adjusted and split-adjusted closes and splits, 1999-2026, 647 tickers | `yfinance`, `src/data.py` |
| [SEC EDGAR XBRL](https://www.sec.gov/edgar/sec-api-documentation) | 10-K fundamentals with filing dates, share counts, SIC codes | `requests`, `src/sec.py` |
| [fja05680/sp500](https://github.com/fja05680/sp500) | daily S&P 500 member lists since 1996 | downloaded once to `data/sp500_membership.csv` |

- **Point in time:** fundamentals are used only after their SEC filing date; each month's universe is that month's index members, including 129 later-removed firms.
- **Known gap:** about 170 members of 2010 were later acquired or delisted and have no free price data.

## Stages

1. Setup: structure, environment, data download
2. Stage 1 data: factors, portfolios, stocks; factor statistics and correlations
3. Replicate SMB and HML from the 6 base portfolios
4. CAPM vs FF3 vs Carhart vs FF5: alphas, betas, R², GRS, out-of-sample R²
5. Residual diagnostics, rolling exposures, risk decomposition
6. Stage 2 data: point-in-time S&P 500 universe, SEC fundamentals, market caps
7. Factor design and survivorship check
8. Construction choice (plain, sector-, beta-neutral) and factor selection on 2011-2018
9. Backtests: performance, vs S&P 500, heatmap, drawdowns, turnover, costs
10. Spanning regressions, sector and time robustness, Ken French long-history check
11. Extensions: residual signals, volatility management, multiple testing
12. Final report and guide questions

## Structure

    fama_french_project/
    ├── data/
    │   ├── french/              Ken French csv files
    │   ├── prices/              Yahoo closes and splits (parquet)
    │   ├── processed/           fundamentals, share counts, CIK and SIC maps
    │   ├── raw/                 SEC company facts json (not in git, ~150 MB)
    │   ├── constituents.csv     current S&P 500 members
    │   └── sp500_membership.csv historical S&P 500 members
    ├── notebooks/               fama_french_analysis.ipynb (sections 1-19)
    ├── src/
    │   ├── data.py              French and Yahoo download and loading, excess returns
    │   ├── sec.py               CIK lookup, SEC company facts, point-in-time fundamentals and shares
    │   ├── regression.py        factor models, Newey-West OLS, GRS, rolling betas, risk decomposition
    │   ├── metrics.py           Sharpe, drawdown, performance tables
    │   ├── signals.py           stock-month panel, universes, factor scores
    │   ├── backtest.py          quintile sorts, long-short and beta-neutral weights, turnover and costs
    │   ├── study.py             Stage 2 experiments: construction grid, selection, robustness
    │   ├── extensions.py        residual signals, volatility management, bootstrap, PSR and Deflated Sharpe
    │   └── plots.py             all figures
    ├── tests/                   regression, replication, backtest, look-ahead and multiple-testing checks
    ├── outputs/                 figures and result tables
    ├── reports/                 final_report.md
    └── requirements.txt

## Running it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python src/data.py     # Ken French files and Yahoo prices (~5 min)
python src/sec.py      # SEC company facts for ~630 firms (~10 min, rate-limited) and fundamentals

pytest tests
(cd notebooks && jupyter nbconvert --to notebook --execute --inplace fama_french_analysis.ipynb)   # ~2 min
```

- The processed data is in git, so the notebook runs without the downloads; `data/raw/` is only needed to rebuild fundamentals.
- SEC asks automated clients to identify themselves: set your own `User-Agent` in `src/sec.py` (`HEADERS`) before downloading.
