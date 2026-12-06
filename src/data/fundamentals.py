"""Fundamental data collection — a second data source beyond yfinance.

Loads company financial information from manually prepared CSV files (per the
product specifications: \"The initial implementation may use manually prepared
CSV files for financial data when a reliable free API is unavailable\") and
aligns fundamental metrics to price dates using their publication dates to
avoid look-ahead bias.

This is a second, independent data source that complements the yfinance
market-data collector in :mod:`src.data.collect`.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

# Required fundamental metrics per the product specifications (#3.2).
FUNDAMENTAL_COLUMNS: list[str] = [
    "revenue",
    "operating_profit",
    "net_profit",
    "total_debt",
    "total_equity",
    "operating_cash_flow",
    "capital_expenditure",
    "roe",
    "roce",
    "operating_margin",
]

# Columns expected in a fundamental CSV file.
FUNDAMENTAL_CSV_COLUMNS: list[str] = [
    "ticker",
    "publication_date",
    "revenue",
    "operating_profit",
    "net_profit",
    "total_debt",
    "total_equity",
    "operating_cash_flow",
    "capital_expenditure",
    "roe",
    "roce",
    "operating_margin",
]


def load_fundamental_csv(
    path: Path | str,
    *,
    ticker: Optional[str] = None,
) -> pd.DataFrame:
    """Load fundamental data from a CSV file.

    The CSV must contain at minimum a ``publication_date`` column and the
    fundamental metric columns. Optionally a ``ticker`` column; if absent the
    ``ticker`` argument is used.

    Args:
        path: Path to the CSV file.
        ticker: Ticker identifier used when the CSV does not contain a
            ``ticker`` column.

    Returns:
        A DataFrame indexed by publication date with fundamental metric
        columns and a ``ticker`` column.

    Raises:
        ValueError: If required columns are missing.
    """
    path = Path(path)
    df = pd.read_csv(path)

    missing = [c for c in FUNDAMENTAL_CSV_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing fundamental columns: {missing}")

    if "ticker" not in df.columns:
        if ticker is None:
            raise ValueError(
                "CSV has no 'ticker' column and no ticker argument provided"
            )
        df["ticker"] = ticker

    df["publication_date"] = pd.to_datetime(df["publication_date"])
    df = df.sort_values("publication_date")
    df = df.set_index("publication_date")
    df.index = pd.to_datetime(df.index)
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)

    logger.info("Loaded %d fundamental rows from %s", len(df), path)
    return df


def load_all_fundamentals(
    directory: Path | str,
    *,
    file_pattern: str = "*_fundamentals.csv",
) -> pd.DataFrame:
    """Load all fundamental CSV files from a directory and concatenate them.

    Args:
        directory: Directory containing fundamental CSV files.
        file_pattern: Glob pattern to match fundamental CSV files.

    Returns:
        A DataFrame indexed by publication date with ``ticker`` and metric
        columns, sorted by date.
    """
    dir_path = Path(directory)
    files = sorted(dir_path.glob(file_pattern))
    if not files:
        logger.warning("No fundamental files matching %s in %s", file_pattern, dir_path)
        return pd.DataFrame(columns=FUNDAMENTAL_CSV_COLUMNS[1:] + ["ticker"])

    frames: list[pd.DataFrame] = []
    for f in files:
        ticker = f.stem.replace("_fundamentals", "").replace("_", ".")
        df = load_fundamental_csv(f, ticker=ticker)
        frames.append(df)

    combined = pd.concat(frames, axis=0).sort_index()
    logger.info("Loaded %d total fundamental rows from %d files", len(combined), len(files))
    return combined


def align_fundamentals_to_prices(
    fundamental: pd.DataFrame,
    price_dates: pd.DatetimeIndex,
    *,
    fill_method: str = "ffill",
) -> pd.DataFrame:
    """Align fundamental data to price dates using publication dates.

    Fundamental features must only use information that was publicly available
    on or before each price date. This function forward-fills each metric so
    that a value only enters after its publication date — avoiding look-ahead
    bias.

    Args:
        fundamental: DataFrame indexed by publication date with fundamental
            metric columns and a ``ticker`` column.
        price_dates: DatetimeIndex of price dates to align to.
        fill_method: How to propagate values forward (``"ffill"`` or ``"bfill"``).

    Returns:
        A DataFrame indexed by ``price_dates`` with forward-filled fundamental
        features (excluding the ``ticker`` column).
    """
    if fundamental is None or fundamental.empty:
        logger.warning("No fundamental data provided; returning empty features")
        return pd.DataFrame(index=price_dates)

    fundamental = fundamental.sort_index()
    fundamental.index = pd.to_datetime(fundamental.index)
    if fundamental.index.tz is not None:
        fundamental.index = fundamental.index.tz_localize(None)

    # Reindex to price dates and forward-fill: each price date gets the most
    # recent fundamental value published on or before that date.
    metric_cols = [c for c in FUNDAMENTAL_COLUMNS if c in fundamental.columns]
    aligned = fundamental[metric_cols].reindex(price_dates, method=fill_method)
    aligned.index = price_dates

    logger.info("Aligned fundamental features for %d price dates", len(price_dates))
    return aligned


def compute_fundamental_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """Compute derived fundamental ratios from raw metrics.

    Adds:
    - ``debt_to_equity`` = total_debt / total_equity
    - ``free_cash_flow`` = operating_cash_flow - capital_expenditure
    - ``cash_flow_to_profit`` = free_cash_flow / net_profit
    - ``revenue_growth`` = pct change of revenue
    - ``earnings_growth`` = pct change of net_profit

    Args:
        df: DataFrame with fundamental metric columns.

    Returns:
        A DataFrame with the original columns plus derived ratios.
    """
    df = df.copy()

    if "total_debt" in df.columns and "total_equity" in df.columns:
        df["debt_to_equity"] = df["total_debt"] / df["total_equity"].replace(0, pd.NA)

    if "operating_cash_flow" in df.columns and "capital_expenditure" in df.columns:
        df["free_cash_flow"] = df["operating_cash_flow"] - df["capital_expenditure"]

    if "free_cash_flow" in df.columns and "net_profit" in df.columns:
        df["cash_flow_to_profit"] = df["free_cash_flow"] / df["net_profit"].replace(0, pd.NA)

    if "revenue" in df.columns:
        df["revenue_growth"] = df["revenue"].pct_change()

    if "net_profit" in df.columns:
        df["earnings_growth"] = df["net_profit"].pct_change()

    return df


def save_fundamentals(
    df: pd.DataFrame,
    output_dir: Path | str,
    *,
    file_format: str = "parquet",
) -> Path:
    """Persist fundamental data to disk.

    Args:
        df: Fundamental DataFrame.
        output_dir: Directory to write into.
        file_format: ``"parquet"`` or ``"csv"``.

    Returns:
        The path to the written file.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if file_format == "parquet":
        path = out_dir / "fundamentals.parquet"
        df.to_parquet(path)
    elif file_format == "csv":
        path = out_dir / "fundamentals.csv"
        df.to_csv(path)
    else:  # pragma: no cover - defensive
        raise ValueError(f"Unsupported file format: {file_format!r}")

    logger.info("Saved fundamentals to %s", path)
    return path


def main() -> None:
    """CLI entry point for fundamental data loading (placeholder)."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    logger.info("Fundamental data module ready. Use functions from src.data.fundamentals.")
