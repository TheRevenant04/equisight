"""Tests for the dashboard module."""

from __future__ import annotations

from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest

import dashboard.app as dashboard_app


@pytest.fixture
def sample_predictions() -> pd.DataFrame:
    """A sample predictions DataFrame."""
    return pd.DataFrame(
        {
            "ticker": ["A.NS", "B.NS", "C.NS"],
            "date": pd.to_datetime(["2020-01-01"] * 3),
            "predicted_return": [0.05, 0.03, 0.01],
            "rank": [1, 2, 3],
        }
    )


def test_load_predictions_parquet(
    sample_predictions: pd.DataFrame, tmp_path: Path
) -> None:
    """_load_predictions should read the latest Parquet predictions file."""
    path = tmp_path / "predictions_20200101.parquet"
    sample_predictions.to_parquet(path, index=False)
    result = dashboard_app._load_predictions(tmp_path)
    assert result is not None
    assert len(result) == 3
    assert list(result.columns) == ["ticker", "date", "predicted_return", "rank"]


def test_load_predictions_csv(sample_predictions: pd.DataFrame, tmp_path: Path) -> None:
    """_load_predictions should read the latest CSV predictions file."""
    path = tmp_path / "predictions_20200101.csv"
    sample_predictions.to_csv(path, index=False)
    result = dashboard_app._load_predictions(tmp_path)
    assert result is not None
    assert len(result) == 3


def test_load_predictions_empty_dir(tmp_path: Path) -> None:
    """_load_predictions should return None for an empty directory."""
    result = dashboard_app._load_predictions(tmp_path)
    assert result is None


def test_load_prices(tmp_path: Path) -> None:
    """_load_prices should read and concatenate price files."""
    df1 = pd.DataFrame(
        {
            "Open": [100.0],
            "High": [101.0],
            "Low": [99.0],
            "Close": [100.5],
            "Adj Close": [100.5],
            "Volume": [1000.0],
        },
        index=pd.to_datetime(["2020-01-01"]),
    )
    df1.to_parquet(tmp_path / "TITAN_NS.parquet")
    result = dashboard_app._load_prices(tmp_path)
    assert result is not None
    assert "ticker" in result.columns
    assert result["ticker"].iloc[0] == "TITAN.NS"


def test_load_holdings(tmp_path: Path) -> None:
    """_load_holdings should read the holdings file."""
    holdings = pd.DataFrame(
        {
            "rebalance_date": pd.to_datetime(["2020-01-01"]),
            "tickers": [["A.NS", "B.NS"]],
            "n_companies": [2],
            "weight": [0.5],
        }
    )
    holdings.to_parquet(tmp_path / "holdings.parquet", index=False)
    result = dashboard_app._load_holdings(tmp_path)
    assert result is not None
    assert len(result) == 1


def test_load_holdings_empty_dir(tmp_path: Path) -> None:
    """_load_holdings should return None for an empty directory."""
    result = dashboard_app._load_holdings(tmp_path)
    assert result is None


def test_try_import_streamlit_returns_none(monkeypatch: pytest.MonkeyPatch) -> None:
    """_try_import_streamlit should return None when streamlit is unavailable."""
    # Force ImportError by blocking streamlit import.
    monkeypatch.setitem(__import__("sys").modules, "streamlit", None)
    result = dashboard_app._try_import_streamlit()
    assert result is None


def test_run_raises_without_streamlit(monkeypatch: pytest.MonkeyPatch) -> None:
    """run() should raise ImportError when streamlit is not installed."""
    monkeypatch.setattr(dashboard_app, "_try_import_streamlit", lambda: None)
    with pytest.raises(ImportError, match="streamlit is not installed"):
        dashboard_app.run()


def test_run_calls_streamlit(monkeypatch: pytest.MonkeyPatch) -> None:
    """run() should call st.set_page_config and st.title when streamlit is available."""
    fake_st = mock.MagicMock()
    monkeypatch.setattr(dashboard_app, "_try_import_streamlit", lambda: fake_st)
    # Mock data loading to return None so the app takes the info branches.
    monkeypatch.setattr(dashboard_app, "_load_predictions", lambda p: None)
    monkeypatch.setattr(dashboard_app, "_load_prices", lambda p: None)
    monkeypatch.setattr(dashboard_app, "_load_holdings", lambda p: None)

    dashboard_app.run()
    fake_st.set_page_config.assert_called_once()
    fake_st.title.assert_called_once()
