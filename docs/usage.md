# Usage

This guide explains every pipeline command, walks through a realistic workflow, and describes expected inputs and outputs.

---

## 1. Command reference

All commands go through the single consolidated CLI entry point [`src/pipeline.py`](../src/pipeline.py):

```bash
python -m src.pipeline <command>
```

| Command | Description | Output |
|---------|-------------|--------|
| `collect` | Collect daily OHLCV market data from Yahoo Finance (`--mode download\|file`, `--incremental`) | Files in `data/raw/` |
| `collect-nse` | Collect NSE India market-structure data (`--incremental`) | Files in `data/raw/nse/` |
| `prepare` | Clean and prepare raw price data | Files in `data/processed/` (`*_clean.parquet`) |
| `features` | Build price/technical/fundamental/market-attention features and forward-return target | Files in `data/processed/` (`*_features.parquet`) |
| `train` | Train candidate models, select best on validation, persist Joblib artefact | File in `models/` (`*.joblib`) |
| `predict` | Load model, generate predictions, rank companies, save timestamped output | File in `data/predictions/` (`predictions*.parquet`) |
| `backtest` | Simulate trading strategies, compute performance metrics vs benchmarks | Files in `data/predictions/` (`backtest_returns.*`, `backtest_metrics.*`, `holdings.parquet`, `exact_holdings.parquet`, `trades.parquet`) |
| `run` | Execute the full pipeline end-to-end (collect → prepare → features → train → predict → backtest) | All of the above |

### Pipeline options

| Option | Values | Description |
|--------|--------|-------------|
| `--mode` | `download` (default), `file` | Data collection regime: fetch fresh from sources, or load cached files only (no network) |
| `--incremental` | flag | Append-only updates: fetch only observations newer than the last stored date per ticker |
| `--verbose` | flag | Enable debug logging |

---

## 2. Typical workflow

Run whichever path matches the setup you chose in the [Setup guide](setup.md).

### From source (local)

```bash
# 0. Prerequisites (once per checkout)
git clone https://github.com/TheRevenant04/equisight.git
cd equisight
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -e .

# 1. Collect market data (fresh from Yahoo Finance)
python -m src.pipeline collect

# 2. Collect NSE India market-structure data (optional)
python -m src.pipeline collect-nse

# 3. Clean and prepare data
python -m src.pipeline prepare

# 4. Build features and forward-return target
python -m src.pipeline features

# 5. Train predictive models
python -m src.pipeline train

# 6. Generate predictions and rank companies
python -m src.pipeline predict

# 7. Simulate trading strategies and compute metrics
python -m src.pipeline backtest

# Or run the full pipeline in one command:
python -m src.pipeline run
```

### Using Docker

All commands below are run from the host terminal. Data directories are mounted so artefacts persist.

```bash
# 0. Build the image
docker build -t equisight .

# 1-7. Run the full pipeline (download regime)
docker run --rm \
  -v "$(pwd)/data:/app/data" \
  -v "$(pwd)/models:/app/models" \
  equisight run

# Or run file regime (cached data, no network):
docker run --rm \
  -v "$(pwd)/data:/app/data" \
  -v "$(pwd)/models:/app/models" \
  equisight run --mode file
```

### A note on order

- **Collect must run before prepare** — cleaning reads raw files from `data/raw/`.
- **Prepare must run before features** — feature building reads cleaned files from `data/processed/`.
- **Features must run before train** — training reads feature files (`*_features.parquet`) from `data/processed/`.
- **Train must run before predict** — prediction loads a model artefact from `models/`.
- **Predict must run before backtest** — backtesting reads ranked predictions from `data/predictions/`.

### Incremental updates

For recurring runs, use `--incremental` to avoid re-downloading historical data:

```bash
python -m src.pipeline collect --incremental
python -m src.pipeline collect-nse --incremental
python -m src.pipeline run --incremental
```

Only observations newer than the last stored date per ticker are fetched and appended. Historical data is never re-downloaded or duplicated.

---

## 3. Data collection (`collect`, `collect-nse`)

### `collect` — Yahoo Finance OHLCV

Downloads daily Open, High, Low, Close, Adjusted Close, and Volume for the configured NSE universe (~450+ tickers, `.NS` suffix), 2015-01-01 to 2025-12-31. Each ticker is written to its own Parquet/CSV file in `data/raw/`.

Example log output:

```
[INFO] Collection complete: 438/452 tickers passed validation (mode=download, incremental=False)
```

Validation reports row count, date range, and missing-column flags per ticker. Failed downloads (delisted/suspended symbols, network errors) are logged and skipped; the pipeline continues with remaining tickers.

### `collect-nse` — NSE India market structure

Fetches equity info (last price, market cap, volume), FII/DII trading activity, bulk/block deals, and delivery quantity per symbol via `nsepython`. Artefacts are written to `data/raw/nse/`. NSE collection degrades gracefully — if endpoints are unreachable, the pipeline continues without NSE data.

---

## 4. Data preparation (`prepare`)

Reads raw price files from `data/raw/`, cleans them, and writes cleaned datasets to `data/processed/` as `*_clean.parquet`. Steps:

1. Standardise dates (timezone-naive, sorted DatetimeIndex).
2. Remove duplicate index entries (keep last).
3. Validate numerical values (non-positive prices coerced to NaN).
4. Adjust for splits/dividends using adjusted close prices.
5. Handle missing values (bounded forward-fill, threshold-based row drops).
6. Flag potential suspensions (consecutive zero-volume days).
7. Align observations across companies via outer join.

---

## 5. Feature engineering (`features`)

Reads cleaned price files and builds:

- **Price-based features**: returns (1/5/10/20/60-day), log returns, rolling volatility, SMA/EMA distances and ratios.
- **Technical indicators**: RSI, MACD, Bollinger Bands, ATR, volume moving averages, relative volume.
- **Fundamental features**: revenue/earnings growth, operating margin, ROE, ROCE, debt-to-equity, free cash flow — forward-filled from publication dates.
- **Market-attention features**: percentile-ranked average volume, market cap, turnover, institutional ownership, analyst coverage.
- **Target variable**: forward 20-trading-day return (`P_{t+20} / P_t - 1`).

Output: `*_features.parquet` files in `data/processed/`, one per ticker.

---

## 6. Model training (`train`)

Combines all feature files into a single panel, splits chronologically (train 60% / validation 20% / test 20% on unique dates), trains candidate models (Linear Regression, Ridge, Random Forest, XGBoost), selects the best on validation data, and evaluates on the untouched test set.

Output: a Joblib model artefact in `models/` (e.g. `random_forest.joblib`), plus validation and test metrics (MAE, RMSE, directional accuracy, rank correlation).

---

## 7. Prediction (`predict`)

Loads the trained model, generates forward-return predictions for the latest feature data, ranks companies by predicted return, and saves timestamped predictions to `data/predictions/` (`predictions*.parquet`).

Output columns: `ticker`, `date`, `predicted_return`, `rank` (1 = highest predicted return).

---

## 8. Trading simulation (`backtest`)

Loads ranked predictions and price panels, simulates:

- **Top-N strategy**: monthly rebalancing, equal-weight top-N by predicted return, transaction costs and slippage on turnover.
- **Buy-and-hold benchmark**: equal-weighted portfolio from first to last date.
- **Momentum strategy**: monthly rebalancing by trailing return, equal-weight top-N.
- **Exact simulation**: capital-reinvestment iteration with running balance, transaction costs, optional stop-loss (-10%), and confidence-based position sizing.

Output: `backtest_returns.*`, `backtest_metrics.*` (cumulative return, annualised return/CAGR, max drawdown, Sharpe ratio, win rate, benchmark-relative return), `holdings.parquet`, `exact_holdings.parquet`, `trades.parquet`.

---

## 9. Dashboard (`dashboard/app.py`)

The Streamlit dashboard displays:

- **Company universe** — tickers in the processed price data.
- **Model predictions** — latest ranked companies by predicted forward return.
- **Portfolio holdings** — positions from the backtest.
- **Strategy performance** — backtest metrics saved to `data/predictions/backtest_metrics.*`.

Run with:

```bash
streamlit run dashboard/app.py
```

The dashboard reads from `data/predictions/` and `data/processed/`, which are produced by running the pipeline first. It is a presentation layer, not the core deliverable.
