"""Tests for the data preparation module."""

from __future__ import annotations

from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from src.data.prepare import (
    PRICE_COLUMNS,
    adjust_for_splits_dividends,
    clean_price_data,
    handle_missing,
    identify_suspended,
    load_raw_price,
    remove_duplicates,
    standardise_dates,
    validate_numerical,
)


@pytest.fixture
def price_df() -> pd.DataFrame:
    """A small OHLCV DataFrame with a DatetimeIndex."""
    index = pd.date_range("2020-01-01", periods=10, freq="D")
    return pd.DataFrame(
        {
            "Open": [100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0, 107.0, 108.0, 109.0],
            "High": [101.0, 102.0, 103.0, 104.0, 105.0, 106.0, 107.0, 108.0, 109.0, 110.0],
            "Low": [99.0, 100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0, 107.0, 108.0],
            "Close": [100.5, 101.5, 102.5, 103.5, 104.5, 105.5, 106.5, 107.5, 108.5, 109.5],
            "Adj Close": [100.5, 101.5, 102.5, 103.5, 104.5, 105.5, 106.5, 107.5, 108.5, 109.5],
            "Volume": [1000.0, 1100.0, 1200.0, 1300.0, 1400.0, 1500.0, 1600.0, 1700.0, 1800.0, 1900.0],
        },
        index=index,
    )


def test_standardise_dates_sorts_and_removes_tz(price_df: pd.DataFrame) -> None:
    """standardise_dates should return a sorted, tz-naive DatetimeIndex."""
    df = price_df.iloc[::-1].copy()
    df.index = df.index.tz_localize("UTC")
    result = standardise_dates(df)
    assert result.index.tz is None
    assert result.index.is_monotonic_increasing


def test_remove_duplicates_keeps_last(price_df: pd.DataFrame) -> None:
    """remove_duplicates should drop duplicate index entries keeping last."""
    df = pd.concat([price_df, price_df.iloc[[0]]])
    result = remove_duplicates(df)
    assert len(result) == len(price_df)
    assert result.index.is_unique


def test_validate_numerical_coerces_invalid(price_df: pd.DataFrame) -> None:
    """validate_numerical should coerce non-positive prices to NaN."""
    df = price_df.copy()
    df.loc[df.index[2], "Close"] = -1.0
    result = validate_numerical(df)
    assert pd.isna(result.loc[df.index[2], "Close"])


def test_handle_missing_forward_fills(price_df: pd.DataFrame) -> None:
    """handle_missing should forward-fill within the limit window."""
    df = price_df.copy()
    df.loc[df.index[3:5], "Close"] = np.nan
    result = handle_missing(df, max_forward_fill=5, drop_threshold=0.5)
    assert not result["Close"].isna().any()


def test_adjust_for_splits_dividends_computes_adj_columns(price_df: pd.DataFrame) -> None:
    """adjust_for_splits_dividends should add adjusted price columns."""
    result = adjust_for_splits_dividends(price_df)
    for col in ["Adj_Open", "Adj_High", "Adj_Low", "Adj_Close"]:
        assert col in result.columns


def test_identify_suspended_flags_zero_volume(price_df: pd.DataFrame) -> None:
    """identify_suspended should flag runs of zero-volume days."""
    df = price_df.copy()
    df.loc[df.index[3:8], "Volume"] = 0.0
    suspended = identify_suspended(df, zero_volume_days=5)
    assert suspended.iloc[7]  # 5th consecutive zero-volume day


def test_clean_price_data_runs_pipeline(price_df: pd.DataFrame) -> None:
    """clean_price_data should run the full pipeline and add is_suspended."""
    result = clean_price_data(price_df, ticker="TITAN.NS")
    assert "is_suspended" in result.columns
    assert "Adj_Close" in result.columns
    assert len(result) <= len(price_df)


def test_load_raw_price_parquet_roundtrip(price_df: pd.DataFrame, tmp_path: Path) -> None:
    """load_raw_price should read back a Parquet file."""
    path = tmp_path / "TITAN_NS.parquet"
    price_df.to_parquet(path)
    result = load_raw_price(path, "TITAN.NS")
    pd.testing.assert_frame_equal(
        result.sort_index(), price_df.sort_index(), check_freq=False
    )


def test_price_columns_constant() -> None:
    """PRICE_COLUMNS should define the expected OHLCV columns."""
    assert PRICE_COLUMNS == ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
