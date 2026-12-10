# Setup

This guide explains how to get Equisight running. There are **two ways to set it up** — pick the one that fits how you like to work, then follow that section top to bottom.

---

## 1. Choose your setup

| | **Local (manual)** | **Docker (all-in-one)** |
| --- | --- | --- |
| What you run | The pipeline from source on your machine | Everything in containers via `docker build` / `docker run` |
| You need installed | Python 3.13+, pip | Docker |
| Data sources | Internet access to Yahoo Finance and NSE India | Same (container has network access) |
| Best for | Developers who want full control and minimal overhead | A fast, reproducible, full-stack run without managing Python |

**Choose Local if** you already have Python 3.13, want to inspect/tweak the code, or want to avoid Docker.
**Choose Docker if** you want the whole stack up with one command and don't want to manage the Python environment yourself.

- Go to the **[Local setup](#3-local-setup)** → you need the *common requirements* in section 2, then section 3.
- Go to the **[Docker setup](#4-docker-setup)** → you need the *common requirements* in section 2, then section 4.

---

## 2. Common requirements (both options)

Regardless of which setup you choose, you need:

- **Python 3.13 or higher** (for local setup).
- **Internet access** to reach Yahoo Finance (`yfinance`) and NSE India (`nsepython`) — required for data collection unless you use the `file` regime with cached data.
- **Internet access once** — to install Python dependencies from PyPI.
- **Disk space** for collected data — the full universe (~450+ tickers, 2015–2025) produces approximately 1.28M daily OHLCV rows plus NSE market-structure files.
- **Write access** to `data/`, `models/`, and `data/predictions/` — the pipeline writes raw data, processed features, model artefacts, predictions, and backtest results at runtime. These directories are gitignored and are not committed to the repository.

No GPU is required — all computation runs on CPU.

---

## 3. Local setup

Run the pipeline from source on your own machine.

### 3.1 Clone the repository

```bash
git clone https://github.com/TheRevenant04/equisight.git
cd equisight
```

### 3.2 Install dependencies

```bash
# Create and activate a virtual environment (recommended)
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On macOS/Linux:
source .venv/bin/activate

# Install the package in editable mode (includes runtime dependencies)
pip install -e .

# Install the dashboard extra if you want to run the Streamlit UI
pip install -e ".[dashboard]"
```

`pip install -e .` installs `yfinance`, `nsepython`, `pandas`, `pyarrow`, `scikit-learn`, `scipy`, `joblib`, and `xgboost`. The `dashboard` extra adds `streamlit` and `plotly`.

### 3.3 Run the pipeline

The consolidated pipeline entry point is `python -m src.pipeline`.

**Full end-to-end run (download regime, fresh data from sources):**

```bash
python -m src.pipeline run
```

**Full end-to-end run (file regime, cached data only, no network):**

```bash
python -m src.pipeline run --mode file
```

**Individual stages:**

```bash
# 1. Collect market data (Yahoo Finance)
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
```

**Incremental updates** (fetch only new observations since the last stored date):

```bash
python -m src.pipeline collect --incremental
python -m src.pipeline collect-nse --incremental
python -m src.pipeline run --incremental
```

See [`docs/usage.md`](usage.md) for the full command reference, typical workflows, and example outputs.

### 3.4 Run the dashboard (optional)

The Streamlit dashboard displays the company universe, model predictions, ranked companies, portfolio holdings, and strategy performance.

```bash
streamlit run dashboard/app.py
```

The dashboard is a presentation layer, not the core deliverable. It reads from `data/predictions/` and `data/processed/`, which are produced by running the pipeline first.

---

## 4. Docker setup

Run the entire pipeline in a container with a single command.

### 4.1 Install Docker and clone the repo

Install **Docker** for your OS, then clone the repository:

```bash
git clone https://github.com/TheRevenant04/equisight.git
cd equisight
```

### 4.2 Build the image

```bash
docker build -t equisight .
```

The `Dockerfile` uses `python:3.13-slim`, installs build tools and Python dependencies (`pip install -e ".[dashboard]"`), copies the source code, and sets the entry point to `python -m src.pipeline` with the default command `run`.

The image does **not** include collected data, processed features, model artefacts, or predictions — these are created at runtime and persisted to mounted volumes.

### 4.3 Run the pipeline

**Full end-to-end run (download regime):**

```bash
docker run --rm \
  -v "$(pwd)/data:/app/data" \
  -v "$(pwd)/models:/app/models" \
  equisight run
```

**Full end-to-end run (file regime, cached data only):**

```bash
docker run --rm \
  -v "$(pwd)/data:/app/data" \
  -v "$(pwd)/models:/app/models" \
  equisight run --mode file
```

**Individual stages:**

```bash
docker run --rm \
  -v "$(pwd)/data:/app/data" \
  -v "$(pwd)/models:/app/models" \
  equisight collect

docker run --rm \
  -v "$(pwd)/data:/app/data" \
  -v "$(pwd)/models:/app/models" \
  equisight backtest
```

The container sets the following environment variables (overridable with `-e`):

| Variable | Description | Default |
|----------|-------------|---------|
| `EQUISIGHT_DATA_DIR` | Directory for collected and processed data | `/app/data` |
| `EQUISIGHT_MODELS_DIR` | Directory for persisted model artefacts | `/app/models` |
| `EQUISIGHT_PREDICTIONS_DIR` | Directory for prediction and backtest outputs | `/app/data/predictions` |

Data and model directories are mounted from the host so artefacts persist across container runs and are not lost when the container is removed.

---

## 5. Automation (cron)

`equisight.cron` provides example cron schedules for automated pipeline runs. Install with:

```bash
crontab equisight.cron
```

Example schedules included (commented out by default):

- **Full pipeline daily at 02:00 UTC** — runs after market close, before the next session.
- **Data collection hourly during market hours** (IST 09:15–15:30 = UTC 03:45–10:00, weekdays) — fetches the latest observations incrementally.

Set `EQUISIGHT_RETRAIN_FREQUENCY_DAYS` to control how often models are retrained (default: 7 days).

Logs are appended to `/app/logs/equisight_cron.log`; ensure the directory exists and is writable.

---

## 6. Full environment variable reference

| Variable | Description | Default |
|----------|-------------|---------|
| `EQUISIGHT_DATA_DIR` | Directory for collected and processed data | `/app/data` |
| `EQUISIGHT_MODELS_DIR` | Directory for persisted model artefacts | `/app/models` |
| `EQUISIGHT_PREDICTIONS_DIR` | Directory for prediction and backtest outputs | `/app/data/predictions` |
| `EQUISIGHT_RETRAIN_FREQUENCY_DAYS` | Days between model retraining in automated runs | `7` |

---

## 7. Troubleshooting

**"No raw price files found"**

The `prepare` and `features` stages expect raw Parquet/CSV files in `data/raw/`. Run `python -m src.pipeline collect` first (download regime) or place existing files there (file regime).

**"No feature files found"**

The `train` stage expects `*_features.parquet` (or `.csv`) files in `data/processed/`. Run `python -m src.pipeline features` first.

**"No model artefact found"**

The `predict` stage looks for `*.joblib` files in `models/`. Run `python -m src.pipeline train` first.

**"No prediction files found"**

The `backtest` stage looks for `predictions*.parquet` (or `.csv`) in `data/predictions/`. Run `python -m src.pipeline predict` first.

**"Failed to download data for <ticker>"**

Individual ticker downloads can fail (delisted symbols, suspended securities, temporary network issues). The pipeline logs failures and continues with remaining tickers. Check the ticker symbol validity and your internet connection.

**"NSE client unavailable"**

The `nsepython` package may be unable to reach NSE India endpoints. NSE data collection degrades gracefully — the pipeline continues without NSE data if the client is unavailable.

**Permission errors writing to `data/` or `models/`**

Ensure the directories exist and are writable. The pipeline creates them automatically (`mkdir -p`), but the parent must be writable by the user running the pipeline.
