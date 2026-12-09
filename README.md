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

## Documentation

See [Product Specifications](docs/product_specifications.md) for the complete requirements, implementation details, and acceptance criteria.
