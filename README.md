# Equisight

**Equisight** is a financial data analytics and predictive modelling project focused on the Indian equity market (NSE). It investigates whether financially strong, relatively overlooked Indian companies exhibit characteristics that predict stronger future stock returns.

## Project Vision

Build a reproducible analytics system that combines fundamental screening with historical market data, predictive modelling, and trading-strategy simulation to identify NSE-listed companies with stronger future returns.

## Problem Statement

Investors often use financial strength, business quality, and market attention to identify potentially attractive companies. However, identifying a financially strong company does not necessarily mean its stock will generate superior future returns. This project investigates whether combining fundamental characteristics with historical price and volume behaviour can improve the identification of companies with stronger future returns.

## Research Question

Can a predictive model combining financial quality, market-attention proxies, and historical market indicators identify NSE-listed companies with stronger future returns than a simple benchmark strategy?

## Market and Scope

- **Country:** India
- **Exchange:** National Stock Exchange of India (NSE)
- **Asset class:** Listed equities
- **Universe:** ~20–30 NSE mid-cap and small-cap companies (consumer goods, food processing, manufacturing, packaging)
- **Prediction horizon:** Next 20 trading days (~one trading month)
- **Historical period:** 2015–2025, subject to availability

## Technical Stack

| Component | Technology |
|-----------|-----------|
| Language | Python |
| Market data | yfinance |
| NSE market-structure data | nsepython (NSE India API) |
| Data processing | Pandas |
| Numerical analysis | NumPy |
| Visualisation | Matplotlib, Seaborn, Plotly |
| Machine learning | Scikit-learn |
| Dashboard | Streamlit |

## Data Sources

| Source | Data | Use |
|--------|------|-----|
| **Yahoo Finance** (`yfinance`) | Daily OHLCV prices, adjusted close, volume | Primary price/volume features |
| **NSE India** (`nsepython`) | Equity quotes, FII/DII flows, bulk/block deals, delivery quantity | Market-structure and attention features |
| **Manual CSVs** (`src/data/fundamentals.py`) | Quarterly financials (revenue, net profit, ROE, debt/equity, etc.) | Fundamental quality features aligned by publication date |

## Dataset scale

The dataset covers **510 NSE tickers** from **2015-01-01 to 2025-12-31** (~2,520 trading days), yielding approximately **1.28M daily OHLCV rows** — satisfying the zoomcamp ">1 million records" data-source criterion. The static `UNIVERSE` in `src/data/collect.py` includes ~450 tickers plus ~60 buffer tickers to keep the total comfortably above 1M even if several symbols are delisted or suspended.

## Pipeline Commands

```
python -m src.data.collect
python -m src.data.collect-nse        # optional: NSE India data
python -m src.data.prepare
python -m src.features.build
python -m src.models.train
python -m src.models.predict
python -m src.strategy.backtest
```

## Automation

The pipeline supports two operating regimes for data collection:

| Regime | Command | Behavior |
|--------|---------|----------|
| **Download** (default) | `python -m src.pipeline collect --mode download` | Fetches fresh data from Yahoo Finance and NSE India. |
| **File** | `python -m src.pipeline collect --mode file` | Loads existing raw files from disk only; no network calls. Fast replication without re-downloading data. |

Use the consolidated pipeline entry point to run the full end-to-end workflow:

```
python -m src.pipeline run                    # download regime (default)
python -m src.pipeline run --mode file        # file regime (cached data only)
```

### Incremental data loading

Both the yfinance collector (`src.data.collect`) and the NSE collector
(`src.data.collect_nse`) support incremental, append-only updates:

```
python -m src.pipeline collect --incremental        # yfinance only
python -m src.pipeline collect-nse --incremental    # NSE delivery data
python -m src.pipeline run --incremental            # full pipeline, incremental collect
```

When `--incremental` is set, only observations newer than the last stored date
per ticker/symbol are fetched and appended to existing files. Historical data is
never re-downloaded or duplicated. Collected artefacts live under `data/raw/`
and `data/raw/nse/` and are intentionally excluded from version control
(`.gitignore`), so they persist on drive across runs.

Cron-friendly schedules are provided in `equisight.cron` (e.g., daily full
pipeline after market close, or hourly data collection during market hours).

## Documentation

See [Product Specifications](docs/product_specifications.md) for the complete requirements, implementation details, and acceptance criteria.
