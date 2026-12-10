# Equisight

**Equisight** is a financial data analytics and predictive modelling platform for the Indian equity market (National Stock Exchange of India). It combines fundamental screening with historical market data, predictive modelling, and trading-strategy simulation to identify NSE-listed companies with stronger future returns.

The platform is designed for investors and analysts who want a systematic, reproducible approach to evaluating overlooked mid- and small-cap companies — turning financial quality and market behaviour into a measurable, testable investment process.

## Table of contents

- [Product overview](#product-overview)
- [Problem](#problem)
- [Features](#features)
- [How it works](#how-it-works)
- [Data](#data)
- [Performance & evaluation](#performance--evaluation)
- [Project dependencies](#project-dependencies)
- [Getting started](#getting-started)
- [Project structure](#project-structure)
- [Configuration](#configuration)
- [Support](#support)

---

## Product overview

Equisight investigates whether financially strong, relatively overlooked Indian companies exhibit characteristics that predict stronger future stock returns. The platform:

1. **Collects** daily OHLCV prices and NSE market-structure data (FII/DII flows, bulk/block deals, delivery quantity) for a curated universe of NSE mid- and small-cap companies.
2. **Cleans and aligns** data across companies, handling splits, dividends, suspensions, and missing observations without look-ahead bias.
3. **Generates** predictive features — price-based returns, technical indicators, fundamental ratios, and market-attention proxies — plus a forward 20-trading-day return target.
4. **Trains** candidate regression models (Linear Regression, Ridge, Random Forest, XGBoost) using chronological train/validation/test splits, with optional hyperparameter tuning.
5. **Ranks** companies by predicted forward return and simulates systematic monthly trading strategies (top-N, buy-and-hold, momentum, and an exact capital-reinvestment variant with stop-loss).
6. **Automates** the full data-to-prediction workflow through a consolidated CLI pipeline, with download and file-based regimes, incremental updates, cron scheduling, and Docker containerisation.
7. **Presents** results through a lightweight Streamlit dashboard and an optional broker integration layer (paper trading and Zerodha Kite Connect skeleton).

---

## Problem

Investors often use financial strength, business quality, and market attention to identify potentially attractive companies. However, identifying a financially strong company does not necessarily mean its stock will generate superior future returns. Equisight addresses this gap by combining fundamental quality characteristics with historical price and volume behaviour to improve the identification of NSE-listed companies with stronger future returns.

The platform focuses on the National Stock Exchange of India (NSE), targeting a universe of approximately 20–30 mid-cap and small-cap companies across consumer goods, food processing, manufacturing, and packaging. The prediction horizon is the next 20 trading days (approximately one trading month), using historical data from 2015–2025 where available.

---

## Features

### Data collection

- **Daily OHLCV prices** from Yahoo Finance (`yfinance`) with the `.NS` suffix for NSE listings.
- **NSE market-structure data** from NSE India (`nsepython`): equity quotes, FII/DII trading activity, bulk/block deals, and delivery quantity — used as market-attention proxies.
- **Fundamental data** from manually prepared CSV files (revenue, net profit, ROE, ROCE, debt/equity, operating margin, free cash flow, etc.), aligned to price dates by publication date to avoid look-ahead bias.
- **Benchmark data** for the NSE mid-cap index (`^NSEMDCP50`) for strategy comparison.
- **Two operating regimes**: `download` (fetch fresh data from sources) and `file` (load existing cached files, no network calls).
- **Incremental loading**: only new observations beyond the last stored date per ticker are fetched and appended; historical data is never re-downloaded or duplicated.

### Data processing

- Date standardisation, duplicate removal, numerical validation (non-positive prices/volumes coerced to NaN).
- Split and dividend adjustment using adjusted close prices.
- Missing-value handling with bounded forward-fill and threshold-based row dropping.
- Suspension identification (consecutive zero-volume days).
- Cross-company date alignment via outer join.

### Feature engineering

- **Price-based features**: daily/log returns over 1, 5, 10, 20, 60-day windows; rolling annualised volatility; distance from and ratios of simple/exponential moving averages.
- **Technical indicators**: RSI, MACD, Bollinger Bands (middle/upper/lower/bandwidth/percent B), Average True Range, volume moving averages and relative volume.
- **Fundamental features**: revenue growth, earnings growth, operating margin, ROE, ROCE, debt-to-equity, free cash flow, cash-flow-to-profit — forward-filled from publication dates.
- **Market-attention features**: percentile-ranked average volume, market capitalisation, turnover, institutional ownership, and analyst coverage.
- **Target variable**: forward 20-trading-day return (`P_{t+20} / P_t - 1`), computed separately from features to prevent leakage.

### Predictive modelling

- **Chronological splits**: train (60%), validation (20%), test (20%) on unique sorted dates — no random shuffling of time-series observations.
- **Candidate models**: Linear Regression, Ridge Regression, Random Forest Regressor, XGBoost Regressor.
- **Baselines**: historical average return, zero-return prediction, momentum (trailing return).
- **Hyperparameter tuning**: GridSearchCV for Ridge, Random Forest, and XGBoost (optional, disabled by default).
- **Model selection**: best model chosen on validation data by rank correlation (configurable to RMSE/MAE/directional accuracy); test set held out for final evaluation.
- **Metrics**: MAE, RMSE, directional accuracy, Spearman rank correlation.

### Trading simulation

- **Model-based top-N strategy**: monthly rebalancing, equal-weight top-N companies by predicted forward return, transaction costs and slippage applied on turnover.
- **Buy-and-hold benchmark**: equal-weighted portfolio held from first to last date.
- **Momentum strategy**: monthly rebalancing by trailing return, equal-weight top-N.
- **Exact simulation**: capital-reinvestment iteration with running balance, transaction costs on turnover, optional stop-loss (-10% default) and confidence-based position sizing.
- **Performance metrics**: cumulative return, annualised return (CAGR), maximum drawdown, annualised volatility, Sharpe ratio, win rate, transaction costs, benchmark-relative return.
- **Rolling returns**: 63-day (~3-month) rolling cumulative returns.

### Automation & operations

- **Consolidated CLI pipeline**: `python -m src.pipeline` with subcommands for each stage (`collect`, `collect-nse`, `prepare`, `features`, `train`, `predict`, `backtest`) and `run` for the full end-to-end workflow.
- **Cron scheduling**: `equisight.cron` provides example schedules for daily full pipeline runs after market close and hourly collection during market hours.
- **Docker containerisation**: `Dockerfile` builds a Python 3.13 image with the pipeline as the entry point; data and model directories are runtime volumes.
- **Dashboard**: Streamlit app (`dashboard/app.py`) displaying the company universe, model predictions, ranked companies, portfolio holdings, and strategy performance.
- **Broker integration**: abstract `BaseBroker` interface with in-memory `PaperBroker` for simulation/testing and a `ZerodhaKiteBroker` skeleton for live execution.

---

## How it works

```
Yahoo Finance (OHLCV, 2015-01-01 to 2025-12-31)
NSE India (nsepython: equity info, FII/DII, deals, delivery)
Manual CSVs (quarterly fundamentals by publication date)
        │
        ▼
┌─────────────────────────────────────────────────────────────┐
│  Data collection  (src.data.collect / src.data.collect_nse) │
│  Two regimes: download (fresh) or file (cached, offline)    │
│  Incremental: append-only, de-duplicated                    │
└─────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────┐
│  Data preparation  (src.data.prepare)                       │
│  Standardise dates, deduplicate, validate numerics,         │
│  adjust for splits/dividends, handle missing values,        │
│  flag suspensions, align across companies                   │
└─────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────┐
│  Feature engineering  (src.features.build)                  │
│  Price/technical/fundamental/market-attention features      │
│  Forward 20-day return target (no leakage)                  │
└─────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────┐
│  Predictive modelling  (src.models.train)                   │
│  Chronological train/val/test split                         │
│  Linear / Ridge / Random Forest / XGBoost                   │
│  Optional GridSearchCV tuning                               │
│  Best model persisted as Joblib artefact                    │
└─────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────┐
│  Prediction & ranking  (src.models.predict)                 │
│  Load model, predict forward returns, rank companies        │
│  Save timestamped predictions                               │
└─────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────┐
│  Trading simulation  (src.strategy.backtest)                │
│  Top-N, buy-and-hold, momentum, exact sim (stop-loss)       │
│  Performance metrics vs benchmark                           │
└─────────────────────────────────────────────────────────────┘
```

### Data

The system uses four kinds of data:

| Data | Description | Location |
|------|-------------|----------|
| Market prices | Daily OHLCV for ~450+ NSE tickers, 2015–2025 (~1.28M rows) | `data/raw/` (gitignored, produced at runtime) |
| NSE market structure | Equity info, FII/DII flows, bulk/block deals, delivery quantity | `data/raw/nse/` (gitignored, produced at runtime) |
| Fundamentals | Quarterly financials aligned by publication date | Manual CSVs loaded via `src.data.fundamentals` |
| Features & target | Engineered features + forward 20-day return | `data/processed/` (produced at runtime) |
| Model artefacts | Trained models persisted with Joblib | `models/` (gitignored, produced at runtime) |
| Predictions | Ranked company predictions with timestamps | `data/predictions/` (produced at runtime) |
| Backtest results | Strategy returns, holdings, trade logs, metrics | `data/predictions/` (produced at runtime) |

Raw data and model artefacts are intentionally excluded from version control (`.gitignore`) and are produced at runtime by the pipeline.

---

## Performance & evaluation

Models are evaluated on chronological train/validation/test splits using:

- **Mean Absolute Error (MAE)**
- **Root Mean Squared Error (RMSE)**
- **Directional accuracy** (sign of prediction matches sign of realised return)
- **Spearman rank correlation** between predicted and realised returns

The selected model is compared against baselines (historical average, zero return, momentum) on the untouched test set.

Trading strategies are simulated with transaction costs and slippage, and evaluated against buy-and-hold and momentum benchmarks using:

- Cumulative return and annualised return (CAGR)
- Maximum drawdown
- Annualised volatility
- Sharpe ratio
- Win rate
- Benchmark-relative return

Run `python -m src.pipeline run` (or `backtest`) to produce `data/predictions/backtest_metrics.*`. Real performance figures require executing the pipeline with live data (data is generated at runtime and is not committed to the repository).

---

## Project dependencies

### Python runtime (`pyproject.toml`)

| Component | Technology | Purpose |
|-----------|-----------|---------|
| Language | Python 3.13+ | Runtime |
| Packaging | `pyproject.toml` | Dependency management, `pip install -e .` |
| Market data | `yfinance>=0.2.0` | Daily OHLCV prices from Yahoo Finance |
| NSE market data | `nsepython>=1.3.0` | NSE India equity info, FII/DII, deals, delivery |
| Data processing | `pandas>=2.0.0` | DataFrame manipulation, time-series alignment |
| Array storage | `pyarrow>=14.0.0` | Parquet read/write backend |
| Numerical analysis | `NumPy` | Vector math, statistical operations |
| Machine learning | `scikit-learn>=1.0.0` | Linear/Ridge/Random Forest models, metrics, GridSearchCV |
| Gradient boosting | `xgboost>=2.0.0` | XGBoost regressor |
| Model persistence | `joblib>=1.0.0` | Save/load trained model artefacts |
| Dashboard | `streamlit>=1.28.0` | Web UI (optional extra) |
| Visualisation | `plotly>=5.0.0` | Interactive charts (optional extra) |

Dev dependencies: `pytest` for unit testing across `src/broker`, `src/data`, `src/features`, `src/models`, `src/strategy`, plus dashboard and pipeline tests.

### Infrastructure services (`Dockerfile`, `equisight.cron`)

| Component | Technology | Purpose |
|-----------|-----------|---------|
| Container | `python:3.13-slim` Docker image | Runtime environment with build tools |
| Entry point | `python -m src.pipeline run` | Full pipeline execution in container |
| Scheduling | `equisight.cron` | Cron schedules for daily/hourly pipeline runs |
| Dashboard | Streamlit | Browser-based presentation layer |
| Broker (live) | Zerodha Kite Connect skeleton | Live execution interface (not implemented by default) |

---

## Getting started

To get Equisight up and running, follow the [**Setup guide**](docs/setup.md). It covers everything you need beforehand — Python 3.13+, an internet connection for data sources — then walks you through configuring the environment, installing dependencies, and running the pipeline either from source or with Docker.

Once it's running, the [**Usage guide**](docs/usage.md) explains the workflow: collecting data, preparing and engineering features, training models, generating predictions, running the trading simulation, and using the dashboard — along with example commands and expected outputs.

---

## Project structure

```
equisight/
├── src/
│   ├── __init__.py
│   ├── pipeline.py              # Consolidated CLI entry point (collect, prepare, features, train, predict, backtest, run)
│   ├── data/
│   │   ├── __init__.py
│   │   ├── collect.py           # Yahoo Finance OHLCV collection (two regimes, incremental)
│   │   ├── collect_nse.py       # NSE India market-structure data (nsepython)
│   │   ├── fundamentals.py      # Manual CSV fundamentals loading and alignment
│   │   └── prepare.py           # Data cleaning, split/dividend adjustment, suspension flags
│   ├── features/
│   │   ├── __init__.py
│   │   └── build.py             # Price/technical/fundamental/market-attention features, target
│   ├── models/
│   │   ├── __init__.py
│   │   ├── train.py             # Chronological split, candidate models, tuning, selection, persistence
│   │   └── predict.py           # Model loading, prediction, ranking, saving
│   ├── strategy/
│   │   ├── __init__.py
│   │   └── backtest.py          # Top-N, buy-and-hold, momentum, exact sim, performance metrics
│   └── broker/
│       ├── __init__.py
│       ├── base.py              # Abstract BaseBroker interface + data models
│       ├── paper.py             # In-memory paper-trading broker
│       └── zerodha.py           # Zerodha Kite Connect skeleton (live execution)
├── dashboard/
│   ├── __init__.py
│   └── app.py                   # Streamlit dashboard (universe, predictions, holdings, performance)
├── models/                      # Trained model artefacts (Joblib, gitignored)
├── notebooks/
│   ├── 01_data_collection.ipynb
│   ├── 02_exploratory_analysis.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_model_training.ipynb
│   └── 05_trading_simulation.ipynb
├── tests/
│   ├── __init__.py
│   ├── broker/
│   ├── data/
│   ├── features/
│   ├── models/
│   ├── strategy/
│   ├── test_dashboard.py
│   └── test_pipeline.py
├── data/                        # Raw, processed, predictions (gitignored, produced at runtime)
├── docs/
│   ├── coding-guidelines.md
│   ├── commit-guidelines.md
│   ├── git-workflow.md
│   ├── issue-management-guidelines.md
│   ├── pr-guidelines.md
│   ├── product_specifications.md
│   ├── setup.md                 # Local and Docker setup instructions
│   └── usage.md                 # Command reference, workflow, examples
├── Dockerfile                   # Python 3.13 container, pipeline as entry point
├── equisight.cron               # Cron schedules for automated pipeline runs
├── main.py                      # Placeholder entry point
├── pyproject.toml               # Project metadata and dependencies
├── README.md                    # This file
└── .gitignore                   # Excludes data/, models/, caches, etc.
```

---

## Configuration

Equisight is configured primarily through the consolidated pipeline CLI and environment variables. The Dockerfile sets the following runtime environment variables:

| Variable | Description | Default |
|----------|-------------|---------|
| `EQUISIGHT_DATA_DIR` | Directory for collected and processed data | `/app/data` |
| `EQUISIGHT_MODELS_DIR` | Directory for persisted model artefacts | `/app/models` |
| `EQUISIGHT_PREDICTIONS_DIR` | Directory for prediction and backtest outputs | `/app/data/predictions` |

### Pipeline CLI options

`python -m src.pipeline` supports the following subcommands:

| Command | Description |
|---------|-------------|
| `collect` | Collect market data (`--mode download\|file`, `--incremental`) |
| `collect-nse` | Collect NSE India market-structure data (`--incremental`) |
| `prepare` | Clean and prepare raw price data |
| `features` | Build features and forward-return target |
| `train` | Train and evaluate predictive models |
| `predict` | Generate predictions and rank companies |
| `backtest` | Simulate trading strategies and compute metrics |
| `run` | Execute the full pipeline end-to-end (`--mode download\|file`, `--incremental`) |

### Cron schedules (`equisight.cron`)

Example schedules (commented out by default; install with `crontab equisight.cron`):

- Full pipeline daily at 02:00 UTC (after market close / before next session).
- Data collection hourly during market hours (IST 09:15–15:30 = UTC 03:45–10:00, weekdays).

Set `EQUISIGHT_RETRAIN_FREQUENCY_DAYS` to control retraining frequency (default: 7 days).

---

## Support

Equisight is a financial analytics platform. Model predictions and simulated trading results are for research and informational purposes only and do not constitute investment advice. Past performance of simulated strategies does not guarantee future results. Stock returns are noisy and difficult to predict; transaction costs, slippage, market regime changes, and survivorship bias can all affect real-world outcomes.

For questions about setup, usage, or integration, refer to the [Setup guide](docs/setup.md) and [Usage guide](docs/usage.md), or open an issue in this repository.
