"""Tests for the fundamental data module (second data source beyond yfinance)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.fundamentals import (
    FUNDAMENTAL_COLUMNS,
    align_fundamentals_to_prices,
    compute_fundamental_ratios,
    load_all_fundamentals,
    load_fundamental_csv,
    save_fundamentals,
)


@pytest.fixture
def fundamental_csv(tmp_path: Path) -> Path:
    """Create a sample fundamental CSV file."""
    df = pd.DataFrame(
        {
            "ticker": ["TITAN.NS"] * 3,
            "publication_date": pd.to_datetime(
                ["2020-03-31", "2020-06-30", "2020-09-30"]
            ),
            "revenue": [1000.0, 1100.0, 1200.0],
            "operating_profit": [200.0, 220.0, 240.0],
            "net_profit": [150.0, 165.0, 180.0],
            "total_debt": [500.0, 520.0, 540.0],
            "total_equity": [1000.0, 1050.0, 1100.0],
            "operating_cash_flow": [180.0, 198.0, 216.0],
            "capital_expenditure": [50.0, 55.0, 60.0],
            "roe": [0.15, 0.157, 0.164],
            "roce": [0.18, 0.185, 0.19],
            "operating_margin": [0.20, 0.20, 0.20],
        }
    )
    path = tmp_path / "TITAN_NS_fundamentals.csv"
    df.to_csv(path, index=False)
    return path


def test_load_fundamental_csv(fundamental_csv: Path) -> None:
    """load_fundamental_csv should read and index by publication date."""
    df = load_fundamental_csv(fundamental_csv, ticker="TITAN.NS")
    assert isinstance(df.index, pd.DatetimeIndex)
    assert "ticker" in df.columns
    assert (df["ticker"] == "TITAN.NS").all()
    assert len(df) == 3


def test_load_fundamental_csv_missing_columns(tmp_path: Path) -> None:
    """load_fundamental_csv should raise if required columns are missing."""
    bad = pd.DataFrame({"ticker": ["A"], "revenue": [1.0]})
    path = tmp_path / "bad.csv"
    bad.to_csv(path, index=False)
    with pytest.raises(ValueError, match="Missing fundamental columns"):
        load_fundamental_csv(path, ticker="A")


def test_load_all_fundamentals(tmp_path: Path, fundamental_csv: Path) -> None:
    """load_all_fundamentals should concatenate all matching CSVs in a dir."""
    # Copy the fixture into a subdirectory to avoid SameFileError
    # (fundamental_csv already lives in tmp_path).
    subdir = tmp_path / "fundamentals"
    subdir.mkdir()
    import shutil

    shutil.copy(fundamental_csv, subdir / "TITAN_NS_fundamentals.csv")
    combined = load_all_fundamentals(subdir)
    assert len(combined) == 3
    assert "ticker" in combined.columns


def test_align_fundamentals_to_prices_forward_fill() -> None:
    """align_fundamentals_to_prices should forward-fill to price dates."""
    pub_dates = pd.to_datetime(["2020-01-03", "2020-01-07"])
    fundamental = pd.DataFrame(
        {"roe": [0.1, 0.12]}, index=pub_dates
    )
    price_dates = pd.date_range("2020-01-01", periods=10, freq="D")
    result = align_fundamentals_to_prices(fundamental, price_dates)

    # Before first publication date, roe should be NaN.
    assert pd.isna(result.loc["2020-01-01", "roe"])
    assert pd.isna(result.loc["2020-01-02", "roe"])
    # After first pub date, forward-filled.
    assert result.loc["2020-01-03", "roe"] == 0.1
    assert result.loc["2020-01-05", "roe"] == 0.1
    assert result.loc["2020-01-07", "roe"] == 0.12


def test_compute_fundamental_ratios() -> None:
    """compute_fundamental_ratios should compute derived ratios."""
    df = pd.DataFrame(
        {
            "total_debt": [500.0, 1000.0],
            "total_equity": [1000.0, 500.0],
            "operating_cash_flow": [180.0, 200.0],
            "capital_expenditure": [50.0, 60.0],
            "net_profit": [150.0, 200.0],
            "revenue": [1000.0, 1100.0],
        }
    )
    result = compute_fundamental_ratios(df)
    assert "debt_to_equity" in result.columns
    assert "free_cash_flow" in result.columns
    assert "cash_flow_to_profit" in result.columns
    assert "revenue_growth" in result.columns
    assert "earnings_growth" in result.columns
    assert np.isclose(result.loc[0, "debt_to_equity"], 0.5)
    assert np.isclose(result.loc[0, "free_cash_flow"], 130.0)


def test_save_and_load_fundamentals(tmp_path: Path) -> None:
    """save_fundamentals should persist and be readable back."""
    df = pd.DataFrame(
        {
            "ticker": ["A.NS"],
            "revenue": [100.0],
            "net_profit": [10.0],
        },
        index=pd.to_datetime(["2020-01-01"]),
    )
    path = save_fundamentals(df, tmp_path, file_format="parquet")
    assert path.exists()
    loaded = pd.read_parquet(path)
    pd.testing.assert_frame_equal(loaded.sort_index(), df.sort_index())


def test_fundamental_columns_constant() -> None:
    """FUNDAMENTAL_COLUMNS should define the required metrics."""
    expected = [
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
    assert FUNDAMENTAL_COLUMNS == expected
