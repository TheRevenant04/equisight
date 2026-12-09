"""Tests for the NSE India data collection module (nsepython)."""

from __future__ import annotations

from pathlib import Path
from unittest import mock

import argparse
import pandas as pd
import pytest

import src.data.collect_nse as nse_module
from src.data.collect_nse import (
    MAX_RETRIES,
    REQUEST_DELAY_SECONDS,
    collect_nse_data,
    fetch_bulk_deals,
    fetch_block_deals,
    fetch_delivery_data,
    fetch_equity_info,
    fetch_fii_dii,
    get_nse_client,
)


@pytest.fixture
def mock_nse_client() -> mock.MagicMock:
    """Return a mocked ``Nse`` client with sample responses."""
    client = mock.MagicMock()
    client.get_quote.return_value = {
        "symbol": "TITAN",
        "companyName": "Titan Company Ltd",
        "lastPrice": 3500.0,
        "pChange": 1.5,
        "marketCap": 300000000000.0,
        "totalTradedVolume": 500000,
        "totalTradedValue": 1750000000.0,
        "dayHigh": 3520.0,
        "dayLow": 3480.0,
        "open": 3490.0,
        "close": 3495.0,
    }
    client.get_fii_dii_data.return_value = [
        {"category": "FII", "buy_value": 1000.0, "sell_value": 800.0, "net_value": 200.0},
        {"category": "DII", "buy_value": 900.0, "sell_value": 950.0, "net_value": -50.0},
    ]
    client.get_bulk_deal_data.return_value = [
        {
            "symbol": "TITAN",
            "clientName": "Client A",
            "buyQuantity": 10000,
            "sellQuantity": 0,
            "price": 3500.0,
        }
    ]
    client.get_block_deal_data.return_value = []
    client.get_delivery_data.return_value = [
        {"symbol": "TITAN", "deliveryQuantity": 50000, "deliveryPercent": 10.0}
    ]
    return client


def test_get_nse_client_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    """get_nse_client should return None when nsepython is not installed."""
    monkeypatch.setattr(nse_module, "Nse", None)
    assert get_nse_client() is None


def test_get_nse_client_success(mock_nse_client: mock.MagicMock) -> None:
    """get_nse_client should initialise and return a client."""
    with mock.patch.object(nse_module, "Nse", return_value=mock_nse_client):
        client = get_nse_client()
        assert client is mock_nse_client


def test_fetch_equity_info(mock_nse_client: mock.MagicMock) -> None:
    """fetch_equity_info should return normalised equity fields."""
    info = fetch_equity_info(mock_nse_client, "TITAN")
    assert info["symbol"] == "TITAN"
    assert info["companyName"] == "Titan Company Ltd"
    assert info["lastPrice"] == 3500.0
    assert "fetched_at" in info
    mock_nse_client.get_quote.assert_called_once_with("TITAN")


def test_fetch_equity_info_empty(mock_nse_client: mock.MagicMock) -> None:
    """fetch_equity_info should return {} when the API returns None."""
    mock_nse_client.get_quote.return_value = None
    assert fetch_equity_info(mock_nse_client, "BAD") == {}


def test_fetch_fii_dii(mock_nse_client: mock.MagicMock) -> None:
    """fetch_fii_dii should return a DataFrame with FII/DII rows."""
    df = fetch_fii_dii(mock_nse_client)
    assert len(df) == 2
    assert "fetched_at" in df.columns
    assert (df["category"] == ["FII", "DII"]).all()


def test_fetch_fii_dii_empty(mock_nse_client: mock.MagicMock) -> None:
    """fetch_fii_dii should return an empty DataFrame on None response."""
    mock_nse_client.get_fii_dii_data.return_value = None
    df = fetch_fii_dii(mock_nse_client)
    assert df.empty


def test_fetch_bulk_deals(mock_nse_client: mock.MagicMock) -> None:
    """fetch_bulk_deals should return a DataFrame of bulk deals."""
    df = fetch_bulk_deals(mock_nse_client)
    assert len(df) == 1
    assert df.iloc[0]["symbol"] == "TITAN"


def test_fetch_block_deals_empty(mock_nse_client: mock.MagicMock) -> None:
    """fetch_block_deals should return an empty DataFrame on empty list."""
    df = fetch_block_deals(mock_nse_client)
    assert df.empty


def test_fetch_delivery_data(mock_nse_client: mock.MagicMock) -> None:
    """fetch_delivery_data should return a DataFrame of delivery rows."""
    df = fetch_delivery_data(mock_nse_client, "TITAN")
    assert len(df) == 1
    assert df.iloc[0]["deliveryQuantity"] == 50000


def test_collect_nse_data_writes_artefacts(
    mock_nse_client: mock.MagicMock, tmp_path: Path
) -> None:
    """collect_nse_data should persist artefacts and return a summary."""
    with mock.patch.object(nse_module, "Nse", return_value=mock_nse_client):
        summary = collect_nse_data(
            universe=["TITAN", "KEI"],
            output_dir=tmp_path,
            file_format="parquet",
        )

    assert "files" in summary
    assert "errors" in summary
    assert "equity_info" in summary
    assert "fii_dii" in summary
    assert "bulk_deals" in summary
    assert "block_deals" in summary
    assert "delivery" in summary

    # Equity info persisted.
    equity_path = tmp_path / "equity_info.parquet"
    assert equity_path.exists()
    loaded = pd.read_parquet(equity_path)
    assert "TITAN" in loaded.index
    assert "KEI" in loaded.index

    # Delivery persisted per symbol.
    assert (tmp_path / "TITAN_delivery.parquet").exists()
    assert (tmp_path / "KEI_delivery.parquet").exists()


def test_collect_nse_data_client_unavailable(tmp_path: Path) -> None:
    """collect_nse_data should degrade gracefully without nsepython."""
    with mock.patch.object(nse_module, "Nse", None):
        summary = collect_nse_data(output_dir=tmp_path, file_format="parquet")
    assert summary["errors"] == ["nsepython client unavailable"]
    assert summary["equity_info"] == {}
    assert summary["fii_dii"].empty


def test_collect_nse_data_csv_format(
    mock_nse_client: mock.MagicMock, tmp_path: Path
) -> None:
    """collect_nse_data should support CSV output format."""
    with mock.patch.object(nse_module, "Nse", return_value=mock_nse_client):
        summary = collect_nse_data(
            universe=["TITAN"],
            output_dir=tmp_path,
            file_format="csv",
            include_delivery=False,
            include_deals=False,
        )
    equity_path = tmp_path / "equity_info.csv"
    assert equity_path.exists()
    loaded = pd.read_csv(equity_path, index_col=0)
    assert "TITAN" in loaded.index


def test_to_dataframe_handles_various_payloads() -> None:
    """_to_dataframe should normalise dicts, lists, DataFrames and None."""
    from src.data.collect_nse import _to_dataframe

    assert _to_dataframe(None).empty
    assert _to_dataframe({"a": 1}).shape == (1, 1)
    assert _to_dataframe([{"a": 1}, {"a": 2}]).shape == (2, 1)
    df = pd.DataFrame({"x": [1, 2]})
    pd.testing.assert_frame_equal(_to_dataframe(df), df)
    assert _to_dataframe("not a dict or list").empty


def test_retry_exhaustion(monkeypatch: pytest.MonkeyPatch) -> None:
    """_retry should return None after exhausting retries."""
    from src.data.collect_nse import _retry

    calls = {"n": 0}

    def always_fail():
        calls["n"] += 1
        raise RuntimeError("transient")

    with mock.patch("src.data.collect_nse.time.sleep"):
        result = _retry(always_fail)
    assert result is None
    assert calls["n"] == MAX_RETRIES


def test_retry_success_on_second_attempt(monkeypatch: pytest.MonkeyPatch) -> None:
    """_retry should return the value once a call succeeds."""
    from src.data.collect_nse import _retry

    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 2:
            raise RuntimeError("transient")
        return "ok"

    with mock.patch("src.data.collect_nse.time.sleep"):
        assert _retry(flaky) == "ok"
    assert calls["n"] == 2


def test_constants_defined() -> None:
    """Module constants should be defined and sensible."""
    assert isinstance(REQUEST_DELAY_SECONDS, float)
    assert REQUEST_DELAY_SECONDS > 0
    assert isinstance(MAX_RETRIES, int)
    assert MAX_RETRIES > 0


def test_merge_append_deduplicates() -> None:
    """_merge_append should concat and drop exact duplicate rows."""
    from src.data.collect_nse import _merge_append

    existing = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    new = pd.DataFrame({"a": [2, 3], "b": ["y", "z"]})
    result = _merge_append(existing, new)
    assert len(result) == 3
    assert set(map(tuple, result.values)) == {(1, "x"), (2, "y"), (3, "z")}


def test_merge_append_empty_existing() -> None:
    """_merge_append should return new when existing is empty."""
    from src.data.collect_nse import _merge_append

    existing = pd.DataFrame()
    new = pd.DataFrame({"a": [1, 2]})
    result = _merge_append(existing, new)
    pd.testing.assert_frame_equal(result.reset_index(drop=True), new)


def test_merge_append_empty_new() -> None:
    """_merge_append should return existing when new is empty."""
    from src.data.collect_nse import _merge_append

    existing = pd.DataFrame({"a": [1, 2]})
    new = pd.DataFrame()
    result = _merge_append(existing, new)
    pd.testing.assert_frame_equal(result.reset_index(drop=True), existing)


def test_collect_nse_incremental_delivery_merges(
    mock_nse_client: mock.MagicMock, tmp_path: Path
) -> None:
    """collect_nse_data incremental=True should merge delivery data with existing."""
    # Pre-seed an existing delivery file for TITAN.
    existing_df = pd.DataFrame(
        {
            "symbol": ["TITAN"],
            "deliveryQuantity": [40000],
            "deliveryPercent": [8.0],
        }
    )
    existing_path = tmp_path / "TITAN_delivery.parquet"
    existing_df.to_parquet(existing_path)

    # New fetch returns a different row for TITAN plus KEI.
    mock_nse_client.get_delivery_data.side_effect = [
        pd.DataFrame(
            {
                "symbol": ["TITAN"],
                "deliveryQuantity": [50000],
                "deliveryPercent": [10.0],
            }
        ),
        pd.DataFrame(
            {
                "symbol": ["KEI"],
                "deliveryQuantity": [30000],
                "deliveryPercent": [5.0],
            }
        ),
    ]
    mock_nse_client.get_quote.return_value = {
        "symbol": "TITAN",
        "companyName": "Titan Company Ltd",
        "lastPrice": 3500.0,
    }

    with mock.patch.object(nse_module, "Nse", return_value=mock_nse_client):
        summary = collect_nse_data(
            universe=["TITAN", "KEI"],
            output_dir=tmp_path,
            file_format="parquet",
            incremental=True,
            include_equity_info=False,
            include_fii_dii=False,
            include_deals=False,
        )

    delivery_path = tmp_path / "TITAN_delivery.parquet"
    assert delivery_path.exists()
    merged = pd.read_parquet(delivery_path)
    # Both old (40000) and new (50000) rows preserved, no duplicates.
    assert len(merged) == 2
    assert set(merged["deliveryQuantity"]) == {40000, 50000}
    # KEI also collected.
    assert (tmp_path / "KEI_delivery.parquet").exists()


def test_collect_nse_incremental_no_overwrite_equity(
    mock_nse_client: mock.MagicMock, tmp_path: Path
) -> None:
    """collect_nse_data incremental=True should refresh equity info snapshot."""
    with mock.patch.object(nse_module, "Nse", return_value=mock_nse_client):
        summary = collect_nse_data(
            universe=["TITAN"],
            output_dir=tmp_path,
            file_format="parquet",
            incremental=True,
            include_delivery=False,
            include_fii_dii=False,
            include_deals=False,
        )
    equity_path = tmp_path / "equity_info.parquet"
    assert equity_path.exists()
    loaded = pd.read_parquet(equity_path)
    assert "TITAN" in loaded.index


def test_load_existing_df_missing_file(tmp_path: Path) -> None:
    """_load_existing_df should return empty DataFrame when file is absent."""
    from src.data.collect_nse import _load_existing_df

    result = _load_existing_df(tmp_path, "nonexistent", file_format="parquet")
    assert result.empty


def test_pipeline_parser_has_mode_and_incremental() -> None:
    """build_parser should expose --mode and --incremental on collect/run."""
    from src.pipeline import build_parser

    parser = build_parser()
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            choices = action.choices
            break

    collect = choices["collect"]
    collect_args = {a.dest for a in collect._actions}
    assert "mode" in collect_args
    assert "incremental" in collect_args

    run = choices["run"]
    run_args = {a.dest for a in run._actions}
    assert "mode" in run_args
    assert "incremental" in run_args


def test_main_collect_passes_mode_incremental() -> None:
    """main should forward --mode and --incremental to run_collect."""
    from src.pipeline import main

    with mock.patch("src.pipeline.run_collect") as mock_collect:
        main(["collect", "--mode", "file", "--incremental"])
    mock_collect.assert_called_once_with(mode="file", incremental=True)


def test_main_run_passes_mode_incremental() -> None:
    """main should forward --mode and --incremental to run_all."""
    from src.pipeline import main

    with mock.patch("src.pipeline.run_all") as mock_run:
        main(["run", "--mode", "file", "--incremental"])
    mock_run.assert_called_once_with(mode="file", incremental=True)
