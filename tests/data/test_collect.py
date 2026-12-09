"""Tests for the data collection module."""

from __future__ import annotations

from pathlib import Path
from unittest import mock

import pandas as pd
import pytest

from src.data.collect import (
    BENCHMARK_TICKER,
    REQUIRED_COLUMNS,
    UNIVERSE,
    download_prices,
    save_raw_data,
    validate_coverage,
)


@pytest.fixture
def sample_price_df() -> pd.DataFrame:
    """Return a small sample OHLCV DataFrame with a DatetimeIndex."""
    index = pd.date_range("2020-01-01", periods=5, freq="D")
    return pd.DataFrame(
        {
            "Open": [100.0, 101.0, 102.0, 103.0, 104.0],
            "High": [101.0, 102.0, 103.0, 104.0, 105.0],
            "Low": [99.0, 100.0, 101.0, 102.0, 103.0],
            "Close": [100.5, 101.5, 102.5, 103.5, 104.5],
            "Adj Close": [100.5, 101.5, 102.5, 103.5, 104.5],
            "Volume": [1000, 1100, 1200, 1300, 1400],
        },
        index=index,
    )


def test_download_prices_returns_dataframe_dict(sample_price_df: pd.DataFrame) -> None:
    """download_prices should return a dict of ticker -> DataFrame."""
    tickers = ["TITAN.NS", "KEI.NS"]
    with mock.patch("src.data.collect.yf.download", return_value=sample_price_df):
        result = download_prices(tickers, "2020-01-01", "2020-01-10")

    assert set(result.keys()) == set(tickers)
    for ticker in tickers:
        assert list(result[ticker].columns) == REQUIRED_COLUMNS
        assert len(result[ticker]) == 5


def test_download_prices_skips_empty(sample_price_df: pd.DataFrame) -> None:
    """download_prices should omit tickers that return empty data."""
    empty_df = pd.DataFrame()
    with mock.patch(
        "src.data.collect.yf.download",
        side_effect=[sample_price_df, empty_df],
    ):
        result = download_prices(["TITAN.NS", "BAD.NS"], "2020-01-01", "2020-01-10")

    assert "TITAN.NS" in result
    assert "BAD.NS" not in result


def test_download_prices_skips_exceptions(sample_price_df: pd.DataFrame) -> None:
    """download_prices should omit tickers that raise exceptions."""
    with mock.patch(
        "src.data.collect.yf.download",
        side_effect=[sample_price_df, RuntimeError("network")],
    ):
        result = download_prices(["TITAN.NS", "BAD.NS"], "2020-01-01", "2020-01-10")

    assert "TITAN.NS" in result
    assert "BAD.NS" not in result


def test_save_raw_data_writes_files(
    sample_price_df: pd.DataFrame, tmp_path: Path
) -> None:
    """save_raw_data should write one file per ticker."""
    data = {"TITAN.NS": sample_price_df, "KEI.NS": sample_price_df}
    written = save_raw_data(data, tmp_path, file_format="parquet")

    assert set(written.keys()) == set(data.keys())
    assert written["TITAN.NS"].suffix == ".parquet"
    assert written["TITAN.NS"].name == "TITAN_NS.parquet"
    assert written["TITAN.NS"].exists()

    # Round-trip check (freq may be lost on disk round-trip).
    loaded = pd.read_parquet(written["TITAN.NS"])
    pd.testing.assert_frame_equal(loaded, sample_price_df, check_freq=False)


def test_save_raw_data_csv_format(
    sample_price_df: pd.DataFrame, tmp_path: Path
) -> None:
    """save_raw_data should support CSV output."""
    data = {"TITAN.NS": sample_price_df}
    written = save_raw_data(data, tmp_path, file_format="csv")
    assert written["TITAN.NS"].suffix == ".csv"

    loaded = pd.read_csv(written["TITAN.NS"], index_col=0, parse_dates=True)
    pd.testing.assert_frame_equal(loaded, sample_price_df, check_freq=False)


def test_validate_coverage_pass(sample_price_df: pd.DataFrame) -> None:
    """validate_coverage should mark sufficient data as passed."""
    reports = validate_coverage(
        {"TITAN.NS": sample_price_df}, ["TITAN.NS"], min_rows=1
    )
    assert reports["TITAN.NS"]["passed"] is True
    assert reports["TITAN.NS"]["row_count"] == 5


def test_validate_coverage_missing_ticker() -> None:
    """validate_coverage should report missing tickers as failed."""
    reports = validate_coverage({}, ["TITAN.NS"])
    assert reports["TITAN.NS"]["present"] is False
    assert reports["TITAN.NS"]["passed"] is False


def test_validate_coverage_missing_columns(sample_price_df: pd.DataFrame) -> None:
    """validate_coverage should flag missing required columns."""
    bad_df = sample_price_df.drop(columns=["Volume"])
    reports = validate_coverage({"TITAN.NS": bad_df}, ["TITAN.NS"])
    assert "Volume" in reports["TITAN.NS"]["missing_columns"]
    assert reports["TITAN.NS"]["passed"] is False


def test_universe_non_empty() -> None:
    """The universe should define a non-empty list of tickers."""
    assert isinstance(UNIVERSE, list)
    assert len(UNIVERSE) > 0
    assert all(isinstance(t, str) for t in UNIVERSE)


def test_universe_supports_million_records() -> None:
    """The universe should be large enough to exceed 1M rows (~2,520
    trading days from 2015-01-01 to 2025-12-31), satisfying the zoomcamp
    ">1 million records" data-source criterion."""
    trading_days = 2520  # approximate trading days over 2015-2025
    projected_rows = len(UNIVERSE) * trading_days
    assert projected_rows > 1_000_000, (
        f"Universe of {len(UNIVERSE)} tickers projects to {projected_rows:,} rows; "
        "need >1M."
    )
    assert len(UNIVERSE) >= 400


def test_benchmark_ticker_defined() -> None:
    """A benchmark ticker should be configured."""
    assert isinstance(BENCHMARK_TICKER, str)
    assert BENCHMARK_TICKER
