"""Tests for the feature engineering module."""

from __future__ import annotations

from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from src.features.build import (
    TARGET_HORIZON,
    ATR_WINDOW,
    BOLLINGER_WINDOW,
    BOLLINGER_NUM_STD,
    EMA_WINDOWS,
    MACD_FAST,
    MACD_SIGNAL,
    MACD_SLOW,
    RETURN_WINDOWS,
    RSI_WINDOW,
    SMA_WINDOWS,
    VOLUME_WINDOWS,
    VOLATILITY_WINDOWS,
    build_features,
    compute_atr,
    compute_bollinger_bands,
    compute_ema,
    compute_fundamental_features,
    compute_log_returns,
    compute_macd,
    compute_market_attention_features,
    compute_price_features,
    compute_returns,
    compute_rolling_volatility,
    compute_rsi,
    compute_sma,
    compute_target,
    compute_technical_features,
    compute_volume_features,
    compute_ma_features,
    save_features,
)


@pytest.fixture
def price_df() -> pd.DataFrame:
    """A sufficiently large OHLCV DataFrame for rolling indicators."""
    index = pd.date_range("2020-01-01", periods=120, freq="B")
    rng = np.random.default_rng(42)
    close = 100 + np.cumsum(rng.normal(0, 1, size=len(index)))
    return pd.DataFrame(
        {
            "Open": close - 0.5,
            "High": close + 1.0,
            "Low": close - 1.0,
            "Close": close,
            "Adj Close": close,
            "Volume": rng.integers(1000, 5000, size=len(index)).astype(float),
        },
        index=index,
    )


def test_compute_returns_columns(price_df: pd.DataFrame) -> None:
    """compute_returns should produce one column per window."""
    result = compute_returns(price_df["Close"], windows=[1, 5, 10])
    assert list(result.columns) == ["ret_1d", "ret_5d", "ret_10d"]
    assert len(result) == len(price_df)


def test_compute_log_returns(price_df: pd.DataFrame) -> None:
    """compute_log_returns should match log(price / price.shift(1))."""
    result = compute_log_returns(price_df["Close"])
    expected = np.log(price_df["Close"] / price_df["Close"].shift(1))
    pd.testing.assert_series_equal(result, expected)


def test_compute_rolling_volatility(price_df: pd.DataFrame) -> None:
    """compute_rolling_volatility should produce annualised vol per window."""
    rets = price_df["Close"].pct_change()
    result = compute_rolling_volatility(rets, windows=[5, 20])
    assert list(result.columns) == ["vol_5d", "vol_20d"]


def test_compute_sma_and_ema(price_df: pd.DataFrame) -> None:
    """compute_sma/compute_ema should match pandas rolling/ewm."""
    sma = price_df["Close"].rolling(20).mean()
    ema = price_df["Close"].ewm(span=20, adjust=False).mean()
    pd.testing.assert_series_equal(compute_sma(price_df["Close"], 20), sma)
    pd.testing.assert_series_equal(compute_ema(price_df["Close"], 20), ema)


def test_compute_ma_features_columns(price_df: pd.DataFrame) -> None:
    """compute_ma_features should include SMA, EMA, distance, and ratio cols."""
    result = compute_ma_features(price_df["Close"])
    for w in SMA_WINDOWS:
        assert f"sma_{w}" in result.columns
        assert f"dist_to_sma_{w}" in result.columns
    for w in EMA_WINDOWS:
        assert f"ema_{w}" in result.columns
        assert f"dist_to_ema_{w}" in result.columns


def test_compute_rsi_range(price_df: pd.DataFrame) -> None:
    """RSI should fall within 0-100."""
    rsi = compute_rsi(price_df["Close"])
    valid = rsi.dropna()
    assert (valid >= 0).all() and (valid <= 100).all()


def test_compute_macd_columns(price_df: pd.DataFrame) -> None:
    """compute_macd should return macd, signal, histogram columns."""
    result = compute_macd(price_df["Close"], fast=MACD_FAST, slow=MACD_SLOW, signal=MACD_SIGNAL)
    assert list(result.columns) == ["macd", "macd_signal", "macd_hist"]


def test_compute_bollinger_bands_columns(price_df: pd.DataFrame) -> None:
    """compute_bollinger_bands should return expected columns."""
    result = compute_bollinger_bands(
        price_df["Close"], window=BOLLINGER_WINDOW, num_std=BOLLINGER_NUM_STD
    )
    assert list(result.columns) == [
        "bb_middle",
        "bb_upper",
        "bb_lower",
        "bb_bandwidth",
        "bb_percent_b",
    ]


def test_compute_atr(price_df: pd.DataFrame) -> None:
    """compute_atr should return a Series of the right length."""
    atr = compute_atr(price_df["High"], price_df["Low"], price_df["Close"])
    assert len(atr) == len(price_df)
    assert (atr.dropna() >= 0).all()


def test_compute_volume_features(price_df: pd.DataFrame) -> None:
    """compute_volume_features should return volume MA and relative volume."""
    result = compute_volume_features(price_df["Volume"], windows=[10, 20])
    assert "vol_ma_10" in result.columns
    assert "rel_vol_10" in result.columns


def test_compute_price_features(price_df: pd.DataFrame) -> None:
    """compute_price_features should combine returns, vol, and MA features."""
    result = compute_price_features(price_df)
    assert "ret_1d" in result.columns
    assert "ret_20d" in result.columns
    assert "vol_20d" in result.columns
    assert "sma_20" in result.columns


def test_compute_technical_features(price_df: pd.DataFrame) -> None:
    """compute_technical_features should include RSI, MACD, BB, ATR, volume."""
    result = compute_technical_features(price_df)
    assert "rsi" in result.columns
    assert "macd" in result.columns
    assert "bb_bandwidth" in result.columns
    assert "atr" in result.columns
    assert "vol_ma_10" in result.columns


def test_compute_target_forward_looking(price_df: pd.DataFrame) -> None:
    """compute_target should shift prices forward by the horizon."""
    target = compute_target(price_df["Close"], horizon=TARGET_HORIZON)
    assert target.name == f"target_{TARGET_HORIZON}d"
    # Last horizon values should be NaN.
    assert target.iloc[-TARGET_HORIZON:].isna().all()
    # Check a known value: target[t] = P[t+20]/P[t] - 1
    t = price_df.index[0]
    expected = price_df["Close"].iloc[TARGET_HORIZON] / price_df["Close"].iloc[0] - 1.0
    assert np.isclose(target.iloc[0], expected)


def test_compute_fundamental_features_forward_fill() -> None:
    """compute_fundamental_features should forward-fill to price dates."""
    pub_dates = pd.to_datetime(["2020-01-03", "2020-01-10"])
    fundamental = pd.DataFrame({"roe": [0.1, 0.12]}, index=pub_dates)
    price_dates = pd.date_range("2020-01-01", periods=10, freq="D")
    result = compute_fundamental_features(fundamental, price_dates)
    # Before first publication date, roe should be NaN.
    assert pd.isna(result.loc["2020-01-01", "roe"])
    assert pd.isna(result.loc["2020-01-02", "roe"])
    # After first pub date, forward-filled.
    assert result.loc["2020-01-03", "roe"] == 0.1
    assert result.loc["2020-01-05", "roe"] == 0.1


def test_compute_market_attention_features(price_df: pd.DataFrame) -> None:
    """compute_market_attention_features should return percentile columns."""
    market_cap = pd.Series(
        np.random.default_rng(1).uniform(1e8, 1e9, size=len(price_df)),
        index=price_df.index,
    )
    result = compute_market_attention_features(price_df, market_cap=market_cap)
    assert "market_cap_pct" in result.columns
    assert "avg_vol_pct" in result.columns
    assert "turnover_pct" in result.columns


def test_build_features_full_pipeline(price_df: pd.DataFrame) -> None:
    """build_features should combine all feature groups plus the target."""
    result = build_features(price_df)
    assert "ret_1d" in result.columns
    assert "rsi" in result.columns
    assert "macd" in result.columns
    assert f"target_{TARGET_HORIZON}d" in result.columns
    assert len(result) == len(price_df)


def test_build_features_excludes_target(price_df: pd.DataFrame) -> None:
    """build_features should omit target when include_target=False."""
    result = build_features(price_df, include_target=False)
    assert not any(c.startswith("target_") for c in result.columns)


def test_save_features_writes_file(price_df: pd.DataFrame, tmp_path: Path) -> None:
    """save_features should write a Parquet file."""
    features = compute_price_features(price_df)
    path = save_features(features, tmp_path, "TITAN.NS")
    assert path.suffix == ".parquet"
    assert path.name == "TITAN_NS_features.parquet"
    loaded = pd.read_parquet(path)
    pd.testing.assert_frame_equal(
        loaded.sort_index(), features.sort_index(), check_freq=False
    )


def test_constants_defined() -> None:
    """Module constants should be positive ints/floats."""
    assert TARGET_HORIZON == 20
    assert RSI_WINDOW == 14
    assert MACD_FAST == 12
    assert MACD_SLOW == 26
    assert MACD_SIGNAL == 9
    assert BOLLINGER_WINDOW == 20
    assert BOLLINGER_NUM_STD == 2.0
    assert ATR_WINDOW == 14
    assert RETURN_WINDOWS == [1, 5, 10, 20, 60]
    assert SMA_WINDOWS == [10, 20, 50, 200]
    assert EMA_WINDOWS == [12, 26]
    assert VOLUME_WINDOWS == [10, 20, 50]
    assert VOLATILITY_WINDOWS == [5, 10, 20, 60]
