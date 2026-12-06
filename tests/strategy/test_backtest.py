"""Tests for the strategy backtesting module."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.strategy.backtest import (
    DEFAULT_TOP_N,
    DEFAULT_TRANSACTION_COST,
    DEFAULT_SLIPPAGE,
    TRADING_DAYS_PER_YEAR,
    compute_drawdown_series,
    compute_performance_metrics,
    simulate_buy_and_hold,
    simulate_momentum_strategy,
    simulate_top_five_strategy,
    save_results,
    _to_price_panel,
    _monthly_rebalancing_dates,
)


@pytest.fixture
def price_panel() -> pd.DataFrame:
    """A date x ticker price panel with an upward trend."""
    dates = pd.date_range("2020-01-01", periods=120, freq="B")
    data = {
        "A.NS": 100 + np.cumsum(np.random.default_rng(1).normal(0.05, 1, size=len(dates))),
        "B.NS": 100 + np.cumsum(np.random.default_rng(2).normal(0.03, 1, size=len(dates))),
        "C.NS": 100 + np.cumsum(np.random.default_rng(3).normal(0.04, 1, size=len(dates))),
        "D.NS": 100 + np.cumsum(np.random.default_rng(4).normal(0.02, 1, size=len(dates))),
        "E.NS": 100 + np.cumsum(np.random.default_rng(5).normal(0.01, 1, size=len(dates))),
    }
    return pd.DataFrame(data, index=dates)


@pytest.fixture
def predictions_df() -> pd.DataFrame:
    """A long-format predictions DataFrame with ranks per rebalancing date."""
    rebalance_dates = pd.to_datetime(
        ["2020-01-02", "2020-02-03", "2020-03-02", "2020-04-01"]
    )
    tickers = ["A.NS", "B.NS", "C.NS", "D.NS", "E.NS"]
    rows = []
    for rd in rebalance_dates:
        for i, ticker in enumerate(tickers):
            rows.append(
                {
                    "ticker": ticker,
                    "date": rd,
                    "predicted_return": 0.05 - i * 0.01,  # A highest, E lowest
                    "rank": i + 1,
                }
            )
    return pd.DataFrame(rows)


def test_to_price_panel() -> None:
    """_to_price_panel should pivot long format to date x ticker."""
    long_df = pd.DataFrame(
        {
            "ticker": ["A", "A", "B", "B"],
            "date": pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-01", "2020-01-02"]),
            "Adj_Close": [100.0, 101.0, 50.0, 51.0],
        }
    )
    panel = _to_price_panel(long_df)
    assert list(panel.columns) == ["A", "B"]
    assert panel.loc[pd.Timestamp("2020-01-01"), "A"] == 100.0
    assert panel.loc[pd.Timestamp("2020-01-02"), "B"] == 51.0


def test_monthly_rebalancing_dates(price_panel: pd.DataFrame) -> None:
    """_monthly_rebalancing_dates should return first trading day of each month."""
    dates = _monthly_rebalancing_dates(price_panel.index)
    assert len(dates) >= 2
    # Each date should be the first of its month (or first trading day).
    months = dates.to_period("M").unique()
    assert len(months) == len(dates)


def test_simulate_top_five_strategy(
    price_panel: pd.DataFrame, predictions_df: pd.DataFrame
) -> None:
    """simulate_top_five_strategy should return returns and holdings."""
    returns, holdings = simulate_top_five_strategy(
        predictions_df, price_panel, top_n=DEFAULT_TOP_N
    )
    assert len(returns) > 0
    assert not holdings.empty
    assert "tickers" in holdings.columns
    assert "n_companies" in holdings.columns
    assert holdings["n_companies"].max() <= DEFAULT_TOP_N


def test_simulate_top_five_strategy_top_n_less_than_universe(
    price_panel: pd.DataFrame, predictions_df: pd.DataFrame
) -> None:
    """simulate_top_five_strategy with top_n=2 should hold only 2 companies."""
    returns, holdings = simulate_top_five_strategy(
        predictions_df, price_panel, top_n=2
    )
    assert holdings["n_companies"].max() <= 2


def test_simulate_top_five_strategy_transaction_costs(
    price_panel: pd.DataFrame, predictions_df: pd.DataFrame
) -> None:
    """Higher transaction costs should not break the simulation."""
    returns, _ = simulate_top_five_strategy(
        predictions_df,
        price_panel,
        top_n=DEFAULT_TOP_N,
        transaction_cost=0.01,
        slippage=0.01,
    )
    assert len(returns) > 0


def test_simulate_buy_and_hold(price_panel: pd.DataFrame) -> None:
    """simulate_buy_and_hold should return a non-empty series."""
    returns = simulate_buy_and_hold(price_panel)
    assert len(returns) == len(price_panel)
    assert (returns == returns.iloc[0]).all()  # constant daily return approx


def test_simulate_momentum_strategy(price_panel: pd.DataFrame) -> None:
    """simulate_momentum_strategy should return a non-empty series."""
    returns = simulate_momentum_strategy(price_panel, lookback=20, top_n=2)
    assert len(returns) > 0


def test_compute_performance_metrics(price_panel: pd.DataFrame) -> None:
    """compute_performance_metrics should return all metrics."""
    returns = pd.Series(
        np.random.default_rng(0).normal(0.001, 0.02, size=252),
        index=pd.date_range("2020-01-01", periods=252, freq="B"),
    )
    metrics = compute_performance_metrics(returns)
    assert isinstance(metrics.cumulative_return, float)
    assert isinstance(metrics.annualised_return, float)
    assert isinstance(metrics.max_drawdown, float)
    assert isinstance(metrics.annualised_volatility, float)
    assert isinstance(metrics.sharpe_ratio, float)
    assert isinstance(metrics.win_rate, float)
    assert 0.0 <= metrics.win_rate <= 1.0


def test_compute_performance_metrics_with_benchmark() -> None:
    """compute_performance_metrics should compute benchmark-relative return."""
    rng = np.random.default_rng(1)
    strat = pd.Series(
        rng.normal(0.001, 0.02, size=252),
        index=pd.date_range("2020-01-01", periods=252, freq="B"),
    )
    bench = pd.Series(
        rng.normal(0.0005, 0.02, size=252),
        index=pd.date_range("2020-01-01", periods=252, freq="B"),
    )
    metrics = compute_performance_metrics(strat, benchmark_returns=bench)
    assert isinstance(metrics.benchmark_relative_return, float)


def test_compute_drawdown_series(price_panel: pd.DataFrame) -> None:
    """compute_drawdown_series should return drawdowns <= 0."""
    returns = pd.Series(
        np.random.default_rng(0).normal(0.001, 0.02, size=100),
        index=pd.date_range("2020-01-01", periods=100, freq="B"),
    )
    dd = compute_drawdown_series(returns)
    assert (dd <= 0).all()
    assert dd.iloc[0] == 0.0  # no drawdown at the start


def test_save_results(tmp_path: Path) -> None:
    """save_results should write returns and metrics files."""
    returns = pd.DataFrame(
        {
            "strategy": [0.001, 0.002, -0.001],
            "benchmark": [0.0005, 0.001, 0.0],
        },
        index=pd.date_range("2020-01-01", periods=3, freq="B"),
    )
    from src.strategy.backtest import PerformanceMetrics

    metrics = {
        "strategy": PerformanceMetrics(
            cumulative_return=0.1,
            annualised_return=0.2,
            max_drawdown=-0.05,
            annualised_volatility=0.15,
            sharpe_ratio=1.0,
            win_rate=0.6,
            n_portfolio_changes=3,
            transaction_costs=0.002,
            benchmark_relative_return=0.02,
        ),
        "benchmark": PerformanceMetrics(
            cumulative_return=0.05,
            annualised_return=0.1,
            max_drawdown=-0.03,
            annualised_volatility=0.12,
            sharpe_ratio=0.8,
            win_rate=0.55,
            n_portfolio_changes=0,
            transaction_costs=0.0,
            benchmark_relative_return=0.0,
        ),
    }
    written = save_results(returns, metrics, tmp_path)
    assert "returns" in written
    assert "metrics" in written
    assert written["returns"].exists()
    assert written["metrics"].exists()


def test_constants() -> None:
    """Module constants should be sensible."""
    assert DEFAULT_TOP_N == 5
    assert DEFAULT_TRANSACTION_COST == 0.001
    assert DEFAULT_SLIPPAGE == 0.0005
    assert TRADING_DAYS_PER_YEAR == 252


def test_simulate_exact_strategy(
    price_panel: pd.DataFrame, predictions_df: pd.DataFrame
) -> None:
    """simulate_exact_strategy should return returns, holdings, and trades."""
    from src.strategy.backtest import simulate_exact_strategy

    returns, holdings, trades = simulate_exact_strategy(
        predictions_df, price_panel, top_n=DEFAULT_TOP_N
    )
    assert len(returns) > 0
    assert not holdings.empty
    assert "capital_before_period" in holdings.columns


def test_simulate_exact_strategy_with_stop_loss(
    price_panel: pd.DataFrame, predictions_df: pd.DataFrame
) -> None:
    """simulate_exact_strategy should support stop-loss and confidence sizing."""
    from src.strategy.backtest import simulate_exact_strategy

    returns, holdings, trades = simulate_exact_strategy(
        predictions_df,
        price_panel,
        top_n=2,
        stop_loss=-0.05,
        position_sizing="confidence",
    )
    assert len(returns) > 0
    assert not holdings.empty


def test_compute_rolling_returns() -> None:
    """compute_rolling_returns should return rolling cumulative returns."""
    from src.strategy.backtest import compute_rolling_returns

    returns = pd.Series(
        np.random.default_rng(0).normal(0.001, 0.02, size=100),
        index=pd.date_range("2020-01-01", periods=100, freq="B"),
    )
    rolling = compute_rolling_returns(returns, window=20)
    assert len(rolling) == len(returns)
    # First 19 should be NaN
    assert rolling.iloc[:19].isna().all()
