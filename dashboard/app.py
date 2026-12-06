"""Lightweight Streamlit dashboard for the Equisight project.

Displays:
- Company universe
- Financial screening results
- Model predictions
- Ranked companies
- Strategy performance
- Benchmark comparison

The dashboard is a presentation layer, not the core deliverable.
Run with: ``streamlit run dashboard/app.py``
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd


def _load_predictions(path: Path | str) -> Optional[pd.DataFrame]:
    """Load the latest predictions file if it exists."""
    import pandas as pd

    p = Path(path)
    files = sorted(p.glob("predictions*.parquet")) + sorted(p.glob("predictions*.csv"))
    if not files:
        return None
    latest = files[-1]
    if latest.suffix == ".parquet":
        return pd.read_parquet(latest)
    return pd.read_csv(latest, parse_dates=["date"])


def _load_prices(path: Path | str) -> Optional[pd.DataFrame]:
    """Load price data from the processed directory if it exists."""
    p = Path(path)
    files = sorted(p.glob("*.parquet")) + sorted(p.glob("*.csv"))
    files = [f for f in files if "_features" not in f.name]
    if not files:
        return None
    frames: list[pd.DataFrame] = []
    for f in files:
        df = pd.read_parquet(f) if f.suffix == ".parquet" else pd.read_csv(f, index_col=0, parse_dates=True)
        df = df.copy()
        df["ticker"] = f.stem.replace("_", ".")
        frames.append(df.reset_index(drop=True))
    if not frames:
        return None
    return pd.concat(frames, ignore_index=True)


def _load_holdings(path: Path | str) -> Optional[pd.DataFrame]:
    """Load the latest holdings file if it exists."""
    p = Path(path)
    files = sorted(p.glob("holdings*"))
    if not files:
        return None
    latest = files[-1]
    if latest.suffix == ".parquet":
        return pd.read_parquet(latest)
    return pd.read_csv(latest, parse_dates=["rebalance_date"])


def _try_import_streamlit():
    """Try to import streamlit; return None if unavailable."""
    try:
        import streamlit as st  # type: ignore
        return st
    except ImportError:  # pragma: no cover - depends on install
        return None


def run() -> None:
    """Run the Streamlit dashboard.

    Requires the ``streamlit`` extra to be installed:
        pip install equisight[dashboard]
    """
    st = _try_import_streamlit()
    if st is None:  # pragma: no cover - depends on install
        raise ImportError(
            "streamlit is not installed. Install the dashboard extra: "
            "pip install equisight[dashboard]"
        )

    st.set_page_config(page_title="Equisight", layout="wide")
    st.title("Equisight — Overlooked Indian Companies")
    st.markdown(
        "Predictive analytics and trading strategy for NSE mid- and small-cap companies."
    )

    # Sidebar controls.
    st.sidebar.header("Controls")
    predictions_dir = st.sidebar.text_input("Predictions directory", "data/predictions")
    prices_dir = st.sidebar.text_input("Prices directory", "data/processed")
    top_n = st.sidebar.number_input("Top N companies", min_value=1, max_value=20, value=5)

    # Load data.
    predictions = _load_predictions(predictions_dir)
    prices = _load_prices(prices_dir)
    holdings = _load_holdings(predictions_dir)

    # Company universe section.
    st.header("Company Universe")
    if prices is not None and not prices.empty:
        tickers = sorted(prices["ticker"].unique()) if "ticker" in prices.columns else []
        st.write(f"**{len(tickers)}** companies in universe")
        st.dataframe(pd.DataFrame({"ticker": tickers}), use_container_width=True)
    else:
        st.info("No price data available. Run the data pipeline first.")

    # Predictions section.
    st.header("Model Predictions")
    if predictions is not None and not predictions.empty:
        latest_date = predictions["date"].max() if "date" in predictions.columns else None
        st.write(f"Latest prediction date: **{latest_date}**")
        latest = predictions[predictions["date"] == latest_date] if latest_date else predictions
        ranked = latest.sort_values("predicted_return", ascending=False).head(top_n)
        st.dataframe(ranked, use_container_width=True)
    else:
        st.info("No predictions available. Run the prediction stage first.")

    # Holdings section.
    st.header("Portfolio Holdings")
    if holdings is not None and not holdings.empty:
        st.dataframe(holdings, use_container_width=True)
    else:
        st.info("No holdings data available. Run the backtest stage first.")

    # Strategy performance section.
    st.header("Strategy Performance")
    st.info("Backtest results are saved to data/predictions/backtest_metrics.*")


def main() -> None:
    """Entry point for ``streamlit run dashboard/app.py``."""
    run()


if __name__ == "__main__":
    main()
