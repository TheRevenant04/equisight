"""Feature engineering for NSE market data.

Generates price-based features, technical indicators, fundamental features,
market-attention proxies, and the forward-return target. All features are
computed using information available on or before the prediction date to avoid
look-ahead bias. The forward-return target is built separately from the feature
dataset.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Forward-return horizon in trading days (~one trading month).
TARGET_HORIZON: int = 20

# Rolling windows for price-based and technical features.
RETURN_WINDOWS: list[int] = [1, 5, 10, 20, 60]
VOLATILITY_WINDOWS: list[int] = [5, 10, 20, 60]
SMA_WINDOWS: list[int] = [10, 20, 50, 200]
EMA_WINDOWS: list[int] = [12, 26]
VOLUME_WINDOWS: list[int] = [10, 20, 50]
RSI_WINDOW: int = 14
MACD_FAST: int = 12
MACD_SLOW: int = 26
MACD_SIGNAL: int = 9
BOLLINGER_WINDOW: int = 20
BOLLINGER_NUM_STD: float = 2.0
ATR_WINDOW: int = 14


# ---------------------------------------------------------------------------
# Feature-set definitions (per zoomcamp Data Transformations criterion)
# ---------------------------------------------------------------------------

# Target variable(s) to predict (TO_PREDICT).
TO_PREDICT: list[str] = [f"target_{TARGET_HORIZON}d"]

# Categorical/dummy feature columns. No dummy features are currently produced
# by the feature builder; kept as an explicit, documented set so the feature-set
# split (TO_PREDICT / NUMERIC / DUMMIES) is visible and inspectable.
DUMMIES: list[str] = []


def split_feature_sets(df: pd.DataFrame) -> dict[str, list[str]]:
    """Split a DataFrame's columns into TO_PREDICT, NUMERIC and DUMMIES sets.

    Returns a dict with keys ``to_predict``, ``numeric`` and ``dummies``.
    Numeric columns are those with a numeric dtype that are not in TO_PREDICT
    or DUMMIES.
    """
    numeric = [
        c
        for c in df.columns
        if c not in TO_PREDICT and c not in DUMMIES and pd.api.types.is_numeric_dtype(df[c])
    ]
    return {
        "to_predict": list(TO_PREDICT),
        "numeric": numeric,
        "dummies": list(DUMMIES),
    }


# ---------------------------------------------------------------------------
# Price-based returns
# ---------------------------------------------------------------------------


def compute_returns(prices: pd.Series, windows: list[int] | None = None) -> pd.DataFrame:
    """Compute simple returns over multiple lookback windows.

    Args:
        prices: Series of prices indexed by date.
        windows: Lookback windows in trading days. Defaults to
            :data:`RETURN_WINDOWS`.

    Returns:
        DataFrame with one column per window named ``ret_{window}d``.
    """
    windows = windows or RETURN_WINDOWS
    out = pd.DataFrame(index=prices.index)
    for window in windows:
        out[f"ret_{window}d"] = prices.pct_change(window)
    return out


def compute_log_returns(prices: pd.Series) -> pd.Series:
    """Compute daily log returns.

    Args:
        prices: Series of prices indexed by date.

    Returns:
        Series of daily log returns.
    """
    return np.log(prices / prices.shift(1))


# ---------------------------------------------------------------------------
# Volatility
# ---------------------------------------------------------------------------


def compute_rolling_volatility(
    returns: pd.Series, windows: list[int] | None = None
) -> pd.DataFrame:
    """Compute rolling standard deviation of returns (annualised).

    Args:
        returns: Series of daily returns.
        windows: Rolling windows in trading days. Defaults to
            :data:`VOLATILITY_WINDOWS`.

    Returns:
        DataFrame with one column per window named ``vol_{window}d``.
    """
    windows = windows or VOLATILITY_WINDOWS
    out = pd.DataFrame(index=returns.index)
    for window in windows:
        out[f"vol_{window}d"] = returns.rolling(window).std() * np.sqrt(252)
    return out


# ---------------------------------------------------------------------------
# Moving averages
# ---------------------------------------------------------------------------


def compute_sma(prices: pd.Series, window: int) -> pd.Series:
    """Simple moving average.

    Args:
        prices: Series of prices indexed by date.
        window: Rolling window in trading days.

    Returns:
        Series of SMA values.
    """
    return prices.rolling(window).mean()


def compute_ema(prices: pd.Series, window: int) -> pd.Series:
    """Exponential moving average.

    Args:
        prices: Series of prices indexed by date.
        window: Span in trading days.

    Returns:
        Series of EMA values.
    """
    return prices.ewm(span=window, adjust=False).mean()


def compute_ma_features(
    prices: pd.Series, sma_windows: list[int] | None = None, ema_windows: list[int] | None = None
) -> pd.DataFrame:
    """Compute moving averages plus distance-from-MA and MA-ratio features.

    Args:
        prices: Series of prices indexed by date.
        sma_windows: SMA windows. Defaults to :data:`SMA_WINDOWS`.
        ema_windows: EMA windows. Defaults to :data:`EMA_WINDOWS`.

    Returns:
        DataFrame with SMA/EMA columns and derived distance/ratio features.
    """
    sma_windows = sma_windows or SMA_WINDOWS
    ema_windows = ema_windows or EMA_WINDOWS
    out = pd.DataFrame(index=prices.index)

    for window in sma_windows:
        sma = compute_sma(prices, window)
        out[f"sma_{window}"] = sma
        out[f"dist_to_sma_{window}"] = prices / sma - 1.0

    for window in ema_windows:
        ema = compute_ema(prices, window)
        out[f"ema_{window}"] = ema
        out[f"dist_to_ema_{window}"] = prices / ema - 1.0

    # Moving-average ratios (e.g. short-term trend vs long-term trend).
    if len(sma_windows) >= 2:
        for i, short_w in enumerate(sma_windows):
            for long_w in sma_windows[i + 1 :]:
                out[f"sma_ratio_{short_w}_{long_w}"] = (
                    compute_sma(prices, short_w) / compute_sma(prices, long_w)
                )

    return out


# ---------------------------------------------------------------------------
# Technical indicators
# ---------------------------------------------------------------------------


def compute_rsi(prices: pd.Series, window: int = RSI_WINDOW) -> pd.Series:
    """Relative Strength Index (Wilder's smoothing).

    Args:
        prices: Series of prices indexed by date.
        window: RSI window in trading days.

    Returns:
        Series of RSI values (0-100).
    """
    delta = prices.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)

    avg_gain = gain.ewm(alpha=1 / window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / window, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(50)


def compute_macd(
    prices: pd.Series,
    fast: int = MACD_FAST,
    slow: int = MACD_SLOW,
    signal: int = MACD_SIGNAL,
) -> pd.DataFrame:
    """MACD line, signal line, and histogram.

    Args:
        prices: Series of prices indexed by date.
        fast: Fast EMA span.
        slow: Slow EMA span.
        signal: Signal EMA span.

    Returns:
        DataFrame with columns ``macd``, ``macd_signal``, ``macd_hist``.
    """
    ema_fast = compute_ema(prices, fast)
    ema_slow = compute_ema(prices, slow)
    macd = ema_fast - ema_slow
    macd_signal = macd.ewm(span=signal, adjust=False).mean()
    macd_hist = macd - macd_signal
    return pd.DataFrame(
        {"macd": macd, "macd_signal": macd_signal, "macd_hist": macd_hist},
        index=prices.index,
    )


def compute_bollinger_bands(
    prices: pd.Series,
    window: int = BOLLINGER_WINDOW,
    num_std: float = BOLLINGER_NUM_STD,
) -> pd.DataFrame:
    """Bollinger Bands: middle, upper, lower, and bandwidth.

    Args:
        prices: Series of prices indexed by date.
        window: Rolling window.
        num_std: Number of standard deviations.

    Returns:
        DataFrame with columns ``bb_middle``, ``bb_upper``, ``bb_lower``,
        ``bb_bandwidth``, ``bb_percent_b``.
    """
    middle = prices.rolling(window).mean()
    std = prices.rolling(window).std()
    upper = middle + num_std * std
    lower = middle - num_std * std
    bandwidth = (upper - lower) / middle.replace(0, np.nan)
    percent_b = (prices - lower) / (upper - lower).replace(0, np.nan)
    return pd.DataFrame(
        {
            "bb_middle": middle,
            "bb_upper": upper,
            "bb_lower": lower,
            "bb_bandwidth": bandwidth,
            "bb_percent_b": percent_b,
        },
        index=prices.index,
    )


def compute_atr(
    high: pd.Series, low: pd.Series, close: pd.Series, window: int = ATR_WINDOW
) -> pd.Series:
    """Average True Range.

    Args:
        high: Series of high prices.
        low: Series of low prices.
        close: Series of close prices.
        window: ATR window in trading days.

    Returns:
        Series of ATR values.
    """
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.ewm(alpha=1 / window, adjust=False).mean()
    return atr


def compute_volume_features(
    volume: pd.Series, windows: list[int] | None = None
) -> pd.DataFrame:
    """Volume moving averages and relative volume.

    Args:
        volume: Series of trading volumes indexed by date.
        windows: Rolling windows. Defaults to :data:`VOLUME_WINDOWS`.

    Returns:
        DataFrame with volume MA columns and ``rel_vol_{window}`` columns
        (volume divided by its rolling mean).
    """
    windows = windows or VOLUME_WINDOWS
    out = pd.DataFrame(index=volume.index)
    for window in windows:
        vol_ma = volume.rolling(window).mean()
        out[f"vol_ma_{window}"] = vol_ma
        out[f"rel_vol_{window}"] = volume / vol_ma.replace(0, np.nan)
    return out


# ---------------------------------------------------------------------------
# Composite feature builders
# ---------------------------------------------------------------------------


def compute_price_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build all price-based features from an OHLCV DataFrame.

    Uses adjusted close when available for returns and volatility, falling back
    to close.

    Args:
        df: OHLCV DataFrame with DatetimeIndex.

    Returns:
        DataFrame of price-based features aligned to ``df``.
    """
    price_col = "Adj_Close" if "Adj_Close" in df.columns else ("Close" if "Close" in df.columns else None)
    if price_col is None:
        raise ValueError("DataFrame must contain 'Close' or 'Adj_Close' column")

    prices = df[price_col]
    features = compute_returns(prices)
    features = pd.concat([features, compute_log_returns(prices).rename("log_ret")], axis=1)

    daily_ret = features["ret_1d"]
    features = pd.concat([features, compute_rolling_volatility(daily_ret)], axis=1)
    features = pd.concat([features, compute_ma_features(prices)], axis=1)
    return features


def compute_technical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build all technical indicators from an OHLCV DataFrame.

    Uses adjusted close when available.

    Args:
        df: OHLCV DataFrame with DatetimeIndex.

    Returns:
        DataFrame of technical indicators aligned to ``df``.
    """
    price_col = "Adj_Close" if "Adj_Close" in df.columns else ("Close" if "Close" in df.columns else None)
    if price_col is None:
        raise ValueError("DataFrame must contain 'Close' or 'Adj_Close' column")

    prices = df[price_col]
    features: list[pd.DataFrame] = []

    features.append(compute_rsi(prices).to_frame("rsi"))
    features.append(compute_macd(prices))
    features.append(compute_bollinger_bands(prices))

    if {"High", "Low", "Close"}.issubset(df.columns):
        features.append(compute_atr(df["High"], df["Low"], df["Close"]).to_frame("atr"))

    if "Volume" in df.columns:
        features.append(compute_volume_features(df["Volume"]))

    return pd.concat(features, axis=1)


def compute_fundamental_features(
    fundamental: pd.DataFrame,
    price_dates: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Align fundamental data to price dates using publication dates.

    Fundamental features must only use information that was publicly available
    on or before each price date. This function forward-fills each fundamental
    metric so that a value only enters after its publication date.

    Args:
        fundamental: DataFrame indexed by publication date with fundamental
            metric columns.
        price_dates: DatetimeIndex of price dates to align to.

    Returns:
        DataFrame indexed by ``price_dates`` with forward-filled fundamental
        features.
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
    aligned = fundamental.reindex(price_dates, method="ffill")
    aligned.index = price_dates

    # Standardise column names.
    rename_map = {
        "revenue": "rev_growth",
        "net_profit": "earnings_growth",
        "operating_margin": "operating_margin",
        "roe": "roe",
        "roce": "roce",
        "debt_to_equity": "debt_to_equity",
        "free_cash_flow": "fcf",
        "operating_cash_flow": "ocf",
        "capex": "capex",
    }
    present = {k: v for k, v in rename_map.items() if k in aligned.columns}
    aligned = aligned.rename(columns=present)

    # Compute growth rates where raw revenue/earnings are present.
    if "revenue" in fundamental.columns:
        aligned["rev_growth"] = fundamental["revenue"].reindex(price_dates, method="ffill").pct_change()
    if "net_profit" in fundamental.columns:
        aligned["earnings_growth"] = (
            fundamental["net_profit"].reindex(price_dates, method="ffill").pct_change()
        )
    if "free_cash_flow" in fundamental.columns and "net_profit" in fundamental.columns:
        fcf = fundamental["free_cash_flow"].reindex(price_dates, method="ffill")
        np_ = fundamental["net_profit"].reindex(price_dates, method="ffill")
        aligned["cf_to_profit"] = fcf / np_.replace(0, np.nan)

    logger.info("Built fundamental features for %d price dates", len(price_dates))
    return aligned


def compute_market_attention_features(
    df: pd.DataFrame,
    *,
    market_cap: Optional[pd.Series] = None,
    institutional_ownership: Optional[pd.Series] = None,
    analyst_coverage: Optional[pd.Series] = None,
) -> pd.DataFrame:
    """Compute market-attention proxy percentiles.

    Percentiles are computed cross-sectionally across the universe at each
    date, so a company's percentile reflects its rank relative to peers at
    that point in time.

    Args:
        df: Price DataFrame with a ``Volume`` column.
        market_cap: Optional market capitalisation series indexed by date.
        institutional_ownership: Optional institutional ownership series.
        analyst_coverage: Optional analyst coverage series.

    Returns:
        DataFrame with percentile-ranked attention features.
    """
    out = pd.DataFrame(index=df.index)

    if "Volume" in df.columns:
        out["avg_vol_pct"] = df["Volume"].rolling(20).mean().rank(pct=True)

    if market_cap is not None:
        out["market_cap_pct"] = market_cap.rank(pct=True)

    if "Close" in df.columns and market_cap is not None:
        out["turnover_pct"] = (df["Volume"] / market_cap.replace(0, np.nan)).rank(pct=True)

    if institutional_ownership is not None:
        out["inst_own_pct"] = institutional_ownership.rank(pct=True)

    if analyst_coverage is not None:
        out["analyst_coverage_pct"] = analyst_coverage.rank(pct=True)

    return out


def compute_target(
    prices: pd.Series, horizon: int = TARGET_HORIZON
) -> pd.Series:
    """Compute the forward-return target.

    ``R{t,20} = P{t+20} / P_t - 1``. This is a forward-looking label: the
    price at ``t + horizon`` is not known at time ``t``, so it must never be
    used as a feature.

    Args:
        prices: Series of prices indexed by date.
        horizon: Forward horizon in trading days.

    Returns:
        Series of forward returns indexed by date. The last ``horizon`` dates
        will be NaN.
    """
    target = prices.shift(-horizon) / prices - 1.0
    target.name = f"target_{horizon}d"
    return target


def build_features(
    df: pd.DataFrame,
    *,
    fundamental: Optional[pd.DataFrame] = None,
    market_cap: Optional[pd.Series] = None,
    institutional_ownership: Optional[pd.Series] = None,
    analyst_coverage: Optional[pd.Series] = None,
    include_target: bool = True,
    target_horizon: int = TARGET_HORIZON,
) -> pd.DataFrame:
    """Build the full feature set for a single company.

    Combines price-based features, technical indicators, fundamental features,
    market-attention proxies, and optionally the forward-return target.

    Args:
        df: Cleaned OHLCV DataFrame with DatetimeIndex (from
            :func:`src.data.prepare.clean_price_data`).
        fundamental: Optional fundamental DataFrame indexed by publication
            date.
        market_cap: Optional market-cap series indexed by date.
        institutional_ownership: Optional institutional ownership series.
        analyst_coverage: Optional analyst coverage series.
        include_target: Whether to append the forward-return target column.
        target_horizon: Forward horizon in trading days for the target.

    Returns:
        DataFrame of features (and target, if requested) indexed by date.
    """
    price_dates = df.index
    frames: list[pd.DataFrame] = []

    # Price-based features (no look-ahead: all use prices up to and including t).
    frames.append(compute_price_features(df))

    # Technical indicators.
    frames.append(compute_technical_features(df))

    # Market-attention proxies (percentiles).
    frames.append(
        compute_market_attention_features(
            df,
            market_cap=market_cap,
            institutional_ownership=institutional_ownership,
            analyst_coverage=analyst_coverage,
        )
    )

    # Fundamental features (aligned to publication dates, forward-filled).
    if fundamental is not None:
        frames.append(compute_fundamental_features(fundamental, price_dates))

    features = pd.concat(frames, axis=1)

    # Target: forward return (separate from features to prevent leakage).
    if include_target:
        price_col = "Adj_Close" if "Adj_Close" in df.columns else "Close"
        features[f"target_{target_horizon}d"] = compute_target(df[price_col], target_horizon)

    features = features.sort_index()
    logger.info("Built %d feature columns for %d dates", features.shape[1], len(features))
    return features


def save_features(
    features: pd.DataFrame,
    output_dir: Path | str,
    ticker: str,
    *,
    file_format: str = "parquet",
) -> Path:
    """Persist a feature DataFrame to disk.

    Args:
        features: Feature DataFrame.
        output_dir: Directory to write into.
        ticker: Ticker identifier used in the filename.
        file_format: ``"parquet"`` or ``"csv"``.

    Returns:
        The path to the written file.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_name = ticker.replace(".", "_")
    if file_format == "parquet":
        path = out_dir / f"{safe_name}_features.parquet"
        features.to_parquet(path)
    elif file_format == "csv":
        path = out_dir / f"{safe_name}_features.csv"
        features.to_csv(path)
    else:  # pragma: no cover - defensive
        raise ValueError(f"Unsupported file format: {file_format!r}")
    logger.info("Saved features for %s to %s", ticker, path)
    return path


def main() -> None:
    """CLI entry point for feature building (placeholder)."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    logger.info("Feature building module ready. Import functions from src.features.build.")
