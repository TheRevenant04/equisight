# Product Requirements Document

# Overlooked Indian Companies: Predictive Analytics and Trading Strategy

**Version:** 2.0  
**Project type:** Financial data analytics and predictive modelling  
**Market:** Indian equity market  
**Exchange:** National Stock Exchange of India (NSE)  
**Primary language:** Python

See [README.md](../README.md) for the project overview, vision, problem statement, research question, market and scope, technical stack, and pipeline commands.

This document contains the implementation deliverables: data collection, processing, feature engineering, predictive modelling, trading strategy, simulation, automation, project structure, milestones, acceptance criteria, risks, and the final deliverable.

---

## 3. Data Collection

### 3.1 Market data

Collect historical daily market data for every company.

Required fields:

- Date.
- Open.
- High.
- Low.
- Close.
- Adjusted close, where available.
- Trading volume.

Primary source:

Yahoo Finance through the `yfinance` Python library.

Additional sources may be used to obtain benchmark data and verify company information.

### 3.2 Fundamental data

Collect available annual company financial information.

Required metrics:

- Revenue.
- Operating profit.
- Net profit.
- Total debt.
- Total equity.
- Operating cash flow.
- Capital expenditure.
- ROE.
- ROCE.
- Operating margin.

Potential sources:

- Yahoo Finance.
- Screener.in.
- NSE company filings.
- Company annual reports.

The initial implementation may use manually prepared CSV files for financial data when a reliable free API is unavailable.

Fundamental information will be updated at its actual publication date or with a conservative reporting lag when the publication date cannot be established.

### 3.3 Market-attention indicators

The project will investigate available proxies for limited market attention:

- Market capitalisation.
- Average trading volume.
- Trading turnover.
- Institutional ownership, where historical data is available.
- Analyst coverage, where reliable data is available.

A low market capitalisation or low trading volume does not prove that a company is overlooked. These indicators will therefore be treated as proxies rather than definitive measurements.

### 3.4 Benchmark data

Collect historical benchmark prices for an appropriate Indian market index.

The primary benchmark should represent the mid-cap and small-cap universe.

Use a suitable Nifty index or an available investable proxy, depending on historical data availability.

A simple equal-weighted buy-and-hold portfolio of the selected companies will also serve as a useful comparison.

### 3.5 Data storage

Store collected data in structured files and a local database where appropriate.

Initial storage:

- Raw market data: Parquet or CSV.
- Fundamental data: CSV or Parquet.
- Processed features: Parquet.
- Model artefacts: Joblib.
- Simulation results: CSV or Parquet.
- Application state and metadata: SQLite.

Retain raw data separately from transformed datasets.

---

## 4. Data Processing and Exploratory Analysis

### 4.1 Data cleaning

The system must:

- Handle missing observations.
- Standardise dates.
- Check duplicate records.
- Validate numerical values.
- Account for stock splits and dividends through adjusted price data where available.
- Identify suspended or delisted securities where possible.
- Align observations across different companies.
- Avoid using future information in historical features.

### 4.2 Exploratory data analysis

Analyse:

- Historical stock returns.
- Daily and monthly volatility.
- Trading volume.
- Market capitalisation.
- Company financial performance.
- Correlations between selected indicators.
- Differences between companies with stronger and weaker financial fundamentals.

### 4.3 Visualisations

Produce:

- Historical price charts.
- Cumulative return charts.
- Return distributions.
- Volatility comparisons.
- Revenue and earnings trends.
- Correlation heatmaps.
- Feature distributions.
- Company-level comparisons.

The exploratory analysis should explain the dataset and provide evidence supporting the selected features.

---

## 5. Feature Engineering

### 5.1 Price-based features

Generate:

- Daily returns.
- 5-day returns.
- 10-day returns.
- 20-day returns.
- 60-day returns.
- Rolling volatility.
- Distance from moving averages.
- Moving-average ratios.

### 5.2 Technical indicators

Generate selected indicators:

- Simple moving averages.
- Exponential moving averages.
- Relative Strength Index (RSI).
- MACD.
- Bollinger Band indicators.
- Average True Range.
- Volume moving averages.
- Relative volume.

Indicators must be calculated using information available on or before the prediction date.

### 5.3 Fundamental features

Where historical information is available, generate:

- Revenue growth.
- Earnings growth.
- Operating margin.
- ROE.
- ROCE.
- Debt-to-equity.
- Free cash flow.
- Cash-flow-to-profit measures.

Fundamental features must be aligned with the date the information became publicly available.

### 5.4 Market-attention features

Generate available proxies:

- Market capitalisation percentile.
- Average trading volume percentile.
- Trading turnover percentile.
- Institutional ownership percentile, where available.
- Analyst coverage percentile, where available.

### 5.5 Target variable

The primary target will be the forward 20-trading-day stock return.

\[
R*{t,20} = \frac{P*{t+20}}{P_t} - 1
\]

The model will estimate the future return using features available at time \(t\).

The target must be calculated separately from the feature dataset to prevent leakage.

---

## 6. Predictive Modelling

### 6.1 Objective

Train and evaluate models that predict future stock returns.

### 6.2 Baseline

Implement a simple baseline before introducing machine learning.

Possible baselines:

- Historical average return.
- Zero-return prediction.
- Simple momentum ranking based on trailing returns.

The baseline will establish whether the trained models provide additional predictive value.

### 6.3 Candidate models

The initial models will include:

1. Linear Regression.
2. Ridge Regression.
3. Random Forest Regressor.

The final selection will depend on validation performance and the quality of the resulting trading strategy.

### 6.4 Model evaluation

Use chronological training, validation and test splits.

Randomly shuffling financial time-series observations is not appropriate.

Evaluate models using:

- Mean Absolute Error.
- Root Mean Squared Error.
- Directional accuracy.
- Rank correlation between predicted and realised returns.

### 6.5 Model selection

Select the model using validation data.

The test dataset must remain untouched until the final evaluation.

The model should be compared against the baseline.

The project must report cases where machine learning does not improve on the baseline.

---

## 7. Trading Strategy

### 7.1 Strategy objective

Convert model predictions into a simple, systematic trading strategy.

### 7.2 Strategy logic

At each monthly rebalancing date:

1. Generate predictions for all eligible companies.
2. Rank companies by predicted 20-day return.
3. Select the top five companies.
4. Allocate equal weights to the selected companies.
5. Hold the portfolio until the next rebalancing date.
6. Repeat the process.

If fewer than five companies have valid predictions, select the available qualifying companies.

### 7.3 Strategy variants

Compare:

- Equal-weighted buy-and-hold portfolio.
- Simple momentum strategy.
- Model-based top-five strategy.

This comparison will help establish whether the model adds value beyond a simple historical-return rule.

### 7.4 Trading assumptions

The simulation must include:

- Monthly rebalancing.
- Equal weighting.
- Transaction costs.
- A slippage assumption.
- No use of future information.
- A consistent treatment of missing price observations.

The project will be long-only.

It will not place actual trades or connect to a brokerage account.

### 7.5 Benchmark comparison

Compare the strategy with:

- An appropriate Nifty benchmark.
- An equal-weighted portfolio of the selected companies.
- The simple momentum strategy.

---

## 8. Trading Simulation and Evaluation

### 8.1 Performance metrics

Calculate:

- Cumulative return.
- Annualised return.
- Maximum drawdown.
- Annualised volatility.
- Sharpe ratio, with the risk-free-rate assumption documented.
- Win rate.
- Number of portfolio changes.
- Estimated transaction costs.
- Benchmark-relative return.

### 8.2 Visualisations

Produce:

- Strategy equity curve.
- Benchmark equity curve.
- Drawdown chart.
- Monthly return comparison.
- Rolling performance.
- Portfolio holdings over time.

### 8.3 Validation

The final test period must not be used for model selection or strategy tuning.

Compare results across:

- Different market conditions.
- Different companies.
- Different rebalancing periods, where appropriate.

Report limitations and periods where the strategy performs poorly.

The project does not need to produce a profitable strategy to be successful. It must demonstrate a sound and reproducible analytical process.

---

## 9. Automation and Deployment

### 9.1 Objective

Create a repeatable workflow that can collect data, generate predictions and produce updated research outputs.

### 9.2 Pipeline

The pipeline will contain:

1. Data collection.
2. Data validation.
3. Feature generation.
4. Model training.
5. Prediction generation.
6. Company ranking.
7. Strategy simulation.
8. Results export.

### 9.3 Execution

The workflow should be executable through Python scripts.

Example commands:

- `python -m src.data.collect`
- `python -m src.data.prepare`
- `python -m src.features.build`
- `python -m src.models.train`
- `python -m src.models.predict`
- `python -m src.strategy.backtest`

The final commands may be consolidated into a single pipeline entry point.

### 9.4 Automation

Use a simple scheduler such as cron or Windows Task Scheduler.

The automated workflow should:

- Refresh available market data.
- Validate new observations.
- Generate the latest features.
- Load the selected model.
- Generate predictions.
- Produce a ranked company list.
- Save results with a timestamp.

Retraining frequency should be configurable.

### 9.5 Dashboard

A lightweight Streamlit dashboard may be included to display:

- Company universe.
- Financial screening results.
- Model predictions.
- Ranked companies.
- Strategy performance.
- Benchmark comparison.

The dashboard is a presentation layer, not the core deliverable.

---

## 10. Technical Stack

| Component            | Technology                                    |
| -------------------- | --------------------------------------------- |
| Language             | Python                                        |
| Market data          | yfinance                                      |
| Data processing      | Pandas                                        |
| Numerical analysis   | NumPy                                         |
| Visualisation        | Matplotlib, Seaborn, Plotly                   |
| Technical indicators | pandas-ta or TA-Lib, subject to compatibility |
| Machine learning     | Scikit-learn                                  |
| Data storage         | Parquet, CSV and SQLite                       |
| Model persistence    | Joblib                                        |
| Dashboard            | Streamlit                                     |
| Scheduling           | Cron or Windows Task Scheduler                |
| Packaging            | Docker                                        |

The implementation should favour the libraries and concepts covered by the Zoomcamp.

---

## 11. Project Structure

Proposed repository structure:

```text
overlooked-indian-companies/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── predictions/
│
├── notebooks/
│   ├── 01_data_collection.ipynb
│   ├── 02_exploratory_analysis.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_model_training.ipynb
│   └── 05_trading_simulation.ipynb
│
├── src/
│   ├── data/
│   │   ├── collect.py
│   │   └── prepare.py
│   │
│   ├── features/
│   │   └── build.py
│   │
│   ├── models/
│   │   ├── train.py
│   │   └── predict.py
│   │
│   ├── strategy/
│   │   └── backtest.py
│   │
│   └── pipeline.py
│
├── models/
│
├── dashboard/
│   └── app.py
│
├── tests/
│
├── requirements.txt
├── Dockerfile
├── README.md
└── .gitignore
```

---

## 12. Development Milestones

### Milestone 1: Data collection

- Define the company universe.
- Download historical prices.
- Collect available financial data.
- Obtain benchmark data.
- Store raw datasets.
- Validate data coverage.

### Milestone 2: Exploratory analysis and features

- Clean and align data.
- Analyse historical returns.
- Generate technical indicators.
- Generate available fundamental features.
- Create the forward-return target.
- Produce exploratory visualisations.

### Milestone 3: Predictive modelling

- Implement baseline predictions.
- Train candidate regression models.
- Validate using chronological splits.
- Compare model performance.
- Select the final model.

### Milestone 4: Trading simulation

- Implement monthly portfolio ranking.
- Select the top five companies.
- Simulate equal-weighted returns.
- Include transaction costs and slippage.
- Compare against benchmarks.
- Evaluate drawdowns and risk-adjusted performance.

### Milestone 5: Automation and presentation

- Convert notebook logic into Python scripts.
- Build a repeatable pipeline.
- Save model artefacts.
- Generate predictions.
- Create the dashboard if time permits.
- Document execution and reproducibility.

---

## 13. Acceptance Criteria

The project is complete when:

- [ ] Historical market data has been collected for at least 10 NSE-listed companies.
- [ ] The data sources and collection process are documented.
- [ ] Data cleaning and exploratory analysis are completed.
- [ ] Predictive features are generated.
- [ ] The forward-return target is constructed without leakage.
- [ ] A baseline prediction method is implemented.
- [ ] At least one predictive model is trained and evaluated.
- [ ] Model selection uses chronological validation.
- [ ] Predictions are converted into a trading strategy.
- [ ] The strategy is simulated on an untouched test period.
- [ ] Transaction costs and slippage are considered.
- [ ] Performance is compared with appropriate benchmarks.
- [ ] The pipeline can be executed using Python scripts.
- [ ] Predictions and simulation results are saved.
- [ ] The repository contains setup and execution instructions.
- [ ] A reviewer can reproduce the main results.

---

## 14. Risks and Limitations

### Data availability

Free historical fundamental data may be incomplete. The project will use price and volume data as its primary time-series dataset and incorporate fundamentals where reliable information is available.

### Data volume

The tradable universe (~20–30 NSE mid- and small-cap companies with daily OHLCV data from 2015–2025) produces well under 1 million records. The Zoomcamp Data Sources criterion for a >1 million record dataset is therefore not met and is treated as a known gap.

To satisfy this criterion, the raw data collection scope would need to be expanded to a broader NSE universe (on the order of 300–400 tickers) while keeping the tradable strategy universe at ~20–30 overlooked companies. This is optional and not required for the minimum passing score.

### Survivorship bias

Using only companies that are currently listed may exclude businesses that failed, were acquired or were delisted.

The limitation must be documented, and historical constituents should be used where feasible.

### Look-ahead bias

Financial statements must only enter the model after their publication dates. Technical features must use only historical observations.

### Overfitting

A small universe and repeated strategy tuning can produce misleading results.

Use chronological validation, a separate test period and simple models.

### Market regime changes

A model that performs well during one market environment may fail in another.

Evaluate performance across different periods and market conditions.

### Transaction costs

Ignoring transaction costs can exaggerate simulated performance.

Use documented cost and slippage assumptions.

### Prediction uncertainty

Stock returns are noisy and difficult to predict. A model's prediction accuracy does not automatically translate into a profitable strategy.

Report both predictive and simulated trading performance.

---

## 15. Final Project Deliverable

The final deliverable will be a reproducible Python-based analytics system that:

1. Collects historical NSE company data.
2. Analyses company fundamentals and market behaviour.
3. Generates predictive features.
4. Trains and evaluates return-prediction models.
5. Ranks companies by predicted future returns.
6. Simulates a systematic monthly trading strategy.
7. Compares strategy performance against benchmarks.
8. Automates the main data-to-prediction workflow.

The project will investigate whether financially strong and relatively overlooked Indian companies can be identified systematically using financial and market data.

**Core product promise: Use data and predictive modelling to turn the search for overlooked Indian companies into a measurable, testable and reproducible trading strategy.**
