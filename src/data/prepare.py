"""Data cleaning and preparation for NSE market data.

Handles missing observations, standardises dates, checks duplicates, validates
numerical values, adjusts for splits/dividends via adjusted close prices,
identifies suspended or delisted securities, aligns observations across
companies, and avoids look-ahead bias.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

# Columns expected in a raw price DataFrame downloaded from Yahoo Finance.
PRICE_COLUMNS: list[str] = [
    "Open",
    "High",
    "Low",
    "Close",
    "Adj Close",
    "Volume",
]


def load_raw_price(path: Path | str, ticker: str) -> pd.DataFrame:
    """Load a raw price file into a DataFrame.

    Reads Parquet or CSV depending on the file extension and ensures the index
    is a timezone-naive ``DatetimeIndex`` sorted in ascending order.

    Args:
        path: Path to the raw price file.
        ticker: Ticker identifier used for logging.

    Returns:
        A DataFrame with a sorted DatetimeIndex.

    Raises:
        ValueError: If the file extension is not supported.
    """
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        df = pd.read_parquet(path)
    elif path.suffix.lower() == ".csv":
        df = pd.read_csv(path, index_col=0, parse_dates=True)
    else:  # pragma: no cover - defensive
        raise ValueError(f"Unsupported file extension: {path.suffix!r}")

    df.index = pd.to_datetime(df.index)
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df = df.sort_index()
    logger.info("Loaded %d rows for %s from %s", len(df), ticker, path)
    return df


def standardise_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure the index is a sorted, timezone-naive DatetimeIndex.

    Args:
        df: Price DataFrame.

    Returns:
        A copy of ``df`` with a standardised index.
    """
    df = df.copy()
    df.index = pd.to_datetime(df.index)
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df = df.sort_index()
    return df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicate index entries, keeping the last occurrence.

    Args:
        df: Price DataFrame.

    Returns:
        A DataFrame with unique index values.
    """
    before = len(df)
    df = df[~df.index.duplicated(keep="last")]
    dropped = before - len(df)
    if dropped:
        logger.warning("Removed %d duplicate rows", dropped)
    return df


def validate_numerical(df: pd.DataFrame) -> pd.DataFrame:
    """Replace non-positive prices/volumes with NaN and log invalid values.

    Negative or zero prices are not valid for return calculations. Volumes
    should be non-negative. Invalid entries are coerced to NaN so downstream
    cleaning can fill or drop them.

    Args:
        df: Price DataFrame.

    Returns:
        A DataFrame with invalid numerical entries replaced by NaN.
    """
    df = df.copy()
    price_cols = [c for c in ["Open", "High", "Low", "Close", "Adj Close"] if c in df.columns]
    for col in price_cols:
        invalid = df[col] <= 0
        if invalid.any():
            logger.warning(
                "Column %s: %d non-positive values coerced to NaN", col, int(invalid.sum())
            )
            df.loc[invalid, col] = float("nan")
    if "Volume" in df.columns:
        invalid_vol = df["Volume"] < 0
        if invalid_vol.any():
            logger.warning(
                "Volume: %d negative values coerced to NaN", int(invalid_vol.sum())
            )
            df.loc[invalid_vol, "Volume"] = float("nan")
    return df


def handle_missing(
    df: pd.DataFrame,
    *,
    max_forward_fill: int = 5,
    drop_threshold: float = 0.5,
) -> pd.DataFrame:
    """Handle missing observations using forward fill and threshold-based drops.

    Missing price values are forward-filled up to ``max_forward_fill``
    consecutive days; beyond that the row is dropped if too many required
    columns are missing (above ``drop_threshold``).

    Args:
        df: Price DataFrame.
        max_forward_fill: Maximum consecutive days to forward-fill.
        drop_threshold: Fraction of required columns that may be missing
            before a row is dropped.

    Returns:
        A DataFrame with missing values handled.
    """
    df = df.copy()
    required = [c for c in PRICE_COLUMNS if c in df.columns]

    # Forward fill prices within the allowed window.
    df[required] = df[required].ffill(limit=max_forward_fill)

    # Drop rows where too many required values are still missing.
    missing_frac = df[required].isna().mean(axis=1)
    before = len(df)
    df = df[missing_frac <= drop_threshold]
    dropped = before - len(df)
    if dropped:
        logger.warning("Dropped %d rows with excessive missing values", dropped)

    # Volume may remain NaN; fill with 0 for missing volume observations.
    if "Volume" in df.columns:
        df["Volume"] = df["Volume"].fillna(0)

    return df


def adjust_for_splits_dividends(df: pd.DataFrame) -> pd.DataFrame:
    """Use adjusted close for price-based calculations where available.

    When ``Adj Close`` is present, derive adjusted Open/High/Low/Close by
    scaling raw prices by the adjustment ratio (Adj Close / Close). This
    accounts for stock splits and dividends without introducing look-ahead
    bias, since the adjustment factor is computed from historical data only.

    Args:
        df: Price DataFrame.

    Returns:
        A DataFrame with adjusted price columns added (``Adj_Open``, etc.)
        and the original columns retained.
    """
    df = df.copy()
    if "Adj Close" not in df.columns or "Close" not in df.columns:
        logger.warning("Adj Close or Close missing; skipping split/dividend adjustment")
        return df

    close = df["Close"]
    adj_close = df["Adj Close"]
    # Avoid division by zero or NaN.
    ratio = adj_close / close.replace(0, float("nan"))
    ratio = ratio.fillna(1.0)

    for raw_col, adj_col in [
        ("Open", "Adj_Open"),
        ("High", "Adj_High"),
        ("Low", "Adj_Low"),
        ("Close", "Adj_Close"),
    ]:
        if raw_col in df.columns:
            df[adj_col] = df[raw_col] * ratio

    logger.info("Computed adjusted prices for split/dividend handling")
    return df


def identify_suspended(df: pd.DataFrame, *, zero_volume_days: int = 5) -> pd.Series:
    """Flag potential suspensions where volume is zero for consecutive days.

    A run of ``zero_volume_days`` or more consecutive zero-volume days is
    treated as a possible trading suspension.

    Args:
        df: Price DataFrame with a ``Volume`` column.
        zero_volume_days: Minimum consecutive zero-volume days to flag.

    Returns:
        A boolean Series indexed by date, True where the date is part of a
        suspected suspension window.
    """
    if "Volume" not in df.columns:
        return pd.Series(False, index=df.index, dtype=bool)

    is_zero = df["Volume"] == 0
    # Count consecutive zero-volume days ending at each date.
    consecutive = is_zero.groupby((~is_zero).cumsum()).cumcount() + 1
    suspended = consecutive >= zero_volume_days
    count = int(suspended.sum())
    if count:
        logger.warning("Identified %d dates as potential suspensions", count)
    return suspended


def align_across_companies(
    data: dict[str, pd.DataFrame],
    *,
    join: str = "outer",
) -> dict[str, pd.DataFrame]:
    """Align all company DataFrames to a common date index.

    Uses an outer join by default so no dates are dropped; missing values are
    left as NaN for downstream handling. All DataFrames are sorted by index.

    Args:
        data: Mapping from ticker to price DataFrame.
        join: Join type passed to ``DataFrame.join`` (``outer`` or ``inner``).

    Returns:
        A mapping from ticker to aligned DataFrame sharing the same index.
    """
    if not data:
        return {}

    common_index: Optional[pd.DatetimeIndex] = None
    for df in data.values():
        idx = df.index
        common_index = idx if common_index is None else common_index.union(idx)
    common_index = common_index.sort_values()

    aligned: dict[str, pd.DataFrame] = {}
    for ticker, df in data.items():
        aligned[ticker] = df.reindex(common_index).sort_index()
        logger.info("Aligned %s to %d dates", ticker, len(common_index))
    return aligned


def clean_price_data(
    df: pd.DataFrame,
    *,
    ticker: str,
    max_forward_fill: int = 5,
    drop_threshold: float = 0.5,
    suspend_zero_volume_days: int = 5,
) -> pd.DataFrame:
    """Run the full cleaning pipeline on a single company's price data.

    Steps: standardise dates, remove duplicates, validate numerical values,
    adjust for splits/dividends, handle missing values, and flag suspensions.

    Args:
        df: Raw price DataFrame.
        ticker: Ticker identifier for logging.
        max_forward_fill: Max consecutive days to forward-fill missing values.
        drop_threshold: Max fraction of missing required columns before drop.
        suspend_zero_volume_days: Consecutive zero-volume days to flag suspension.

    Returns:
        A cleaned DataFrame with adjusted price columns and a
        ``is_suspended`` boolean column.
    """
    logger.info("Cleaning price data for %s (%d rows)", ticker, len(df))
    df = standardise_dates(df)
    df = remove_duplicates(df)
    df = validate_numerical(df)
    df = adjust_for_splits_dividends(df)
    df = handle_missing(df, max_forward_fill=max_forward_fill, drop_threshold=drop_threshold)
    df["is_suspended"] = identify_suspended(df, zero_volume_days=suspend_zero_volume_days)
    logger.info("Cleaned data for %s: %d rows remain", ticker, len(df))
    return df


def main() -> None:
    """CLI entry point for data preparation (placeholder)."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    logger.info("Data preparation module ready. Import functions from src.data.prepare.")


if __name__ == "__main__":
    main()
