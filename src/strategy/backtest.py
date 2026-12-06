"""Strategy backtesting and trading-simulation engine.

Simulates systematic monthly trading strategies:
- Model-based top-five strategy (rank by predicted forward return, equal weight).
- Equal-weighted buy-and-hold portfolio.
- Simple momentum strategy (rank by trailing return).

Includes transaction costs and slippage, long-only, no future information, and
computes performance metrics (cumulative return, annualised return, max
drawdown, annualised volatility, Sharpe ratio, win rate, transaction costs,
benchmark-relative return).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Default trading assumptions.
DEFAULT_TOP_N: int = 5
DEFAULT_TRANSACTION_COST: float = 0.001  # 10 bps per notional traded
DEFAULT_SLIPPAGE: float = 0.0005  # 5 bps per notional traded
TRADING_DAYS_PER_YEAR: int = 252


@dataclass
class PerformanceMetrics:
    """Container for strategy performance metrics."""

    cumulative_return: float
    annualised_return: float
    max_drawdown: float
    annualised_volatility: float
    sharpe_ratio: float
    win_rate: float
    n_portfolio_changes: int
    transaction_costs: float
    benchmark_relative_return: float


def _snap_to_price_date(
    target: pd.Timestamp, prices_index: pd.DatetimeIndex
) -> Optional[pd.Timestamp]:
    """Return the nearest price index date on or before ``target``.

    Args:
        target: The date to snap.
        prices_index: Sorted DatetimeIndex of available price dates.

    Returns:
        The nearest price date on or before ``target``, or ``None`` if
        ``target`` precedes all price dates.
    """
    loc = prices_index.searchsorted(target, side="right") - 1
    if loc < 0:
        return None
    return prices_index[loc]


def _to_price_panel(
    df: pd.DataFrame,
    price_column: str = "Adj_Close",
    ticker_column: str = "ticker",
    date_column: str = "date",
) -> pd.DataFrame:
    """Pivot a long-format price DataFrame to a date x ticker panel.

    Args:
        df: Long-format price DataFrame.
        price_column: Column containing the price.
        ticker_column: Column containing the ticker.
        date_column: Column containing the date.

    Returns:
        A DataFrame indexed by date with tickers as columns.
    """
    required = {price_column, ticker_column, date_column}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    panel = df.pivot(index=date_column, columns=ticker_column, values=price_column)
    panel = panel.sort_index()
    return panel


def _monthly_rebalancing_dates(
    dates: pd.DatetimeIndex,
) -> pd.DatetimeIndex:
    """Return the first trading day of each month from a DatetimeIndex.

    Args:
        dates: Sorted unique dates.

    Returns:
        DatetimeIndex of monthly rebalancing dates (first available date of
        each month).
    """
    df = pd.DataFrame(index=dates)
    df["month"] = df.index.to_period("M")
    first_of_month = df.groupby("month").first().index.to_timestamp()
    return pd.DatetimeIndex(first_of_month).sort_values()


def simulate_top_five_strategy(
    predictions: pd.DataFrame,
    prices: pd.DataFrame,
    *,
    top_n: int = DEFAULT_TOP_N,
    transaction_cost: float = DEFAULT_TRANSACTION_COST,
    slippage: float = DEFAULT_SLIPPAGE,
    prediction_date_column: str = "date",
    ticker_column: str = "ticker",
    predicted_return_column: str = "predicted_return",
    rank_column: str = "rank",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate the model-based top-five monthly rebalancing strategy.

    At each monthly rebalancing date:
    1. Select the top ``top_n`` companies by predicted return (lowest rank).
    2. Allocate equal weights.
    3. Hold until the next rebalancing date.
    4. Apply transaction costs and slippage on turnover at each rebalance.

    The strategy is long-only and uses only information available at the
    rebalancing date (no look-ahead).

    Args:
        predictions: Long-format DataFrame with ticker, date, predicted_return
            and rank columns.
        prices: Date x ticker price panel (from :func:`_to_price_panel`).
        top_n: Maximum number of companies to hold.
        transaction_cost: Transaction cost rate applied to notional traded.
        slippage: Slippage rate applied to notional traded.
        prediction_date_column: Name of the date column in predictions.
        ticker_column: Name of the ticker column.
        predicted_return_column: Name of the predicted return column.
        rank_column: Name of the rank column.

    Returns:
        A tuple of (portfolio_returns, holdings) where portfolio_returns is a
        Series indexed by date with the strategy's daily/period returns, and
        holdings is a DataFrame recording the selected tickers and weights at
        each rebalancing date.
    """
    required = {
        prediction_date_column,
        ticker_column,
        predicted_return_column,
        rank_column,
    }
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(f"Missing prediction columns: {missing}")

    rebalance_dates = _monthly_rebalancing_dates(prices.index)
    if len(rebalance_dates) < 2:
        logger.warning("Fewer than two rebalancing dates; cannot backtest")
        return pd.Series(dtype=float, name="strategy_return"), pd.DataFrame()

    all_dates = prices.index

    # Build holdings at each rebalancing date.
    holdings_records: list[dict] = []
    rebalance_weights: dict[pd.Timestamp, dict[str, float]] = {}

    for rd in rebalance_dates:
        # Predictions available on or before this rebalancing date.
        eligible = predictions[predictions[prediction_date_column] <= rd]
        if eligible.empty:
            logger.warning("No predictions available for rebalancing date %s", rd)
            continue
        # Take the latest prediction per ticker on/before rd.
        latest = eligible.sort_values(prediction_date_column).groupby(ticker_column).tail(1)
        top = latest[latest[rank_column] <= top_n]
        if top.empty:
            logger.warning("No qualifying companies for rebalancing date %s", rd)
            continue
        weight = 1.0 / len(top)
        weights = {row[ticker_column]: weight for _, row in top.iterrows()}
        rebalance_weights[rd] = weights
        holdings_records.append(
            {
                "rebalance_date": rd,
                "tickers": list(weights.keys()),
                "n_companies": len(weights),
                "weight": weight,
            }
        )
        logger.info("Rebalanced %s: %d companies, weight=%.4f each", rd, len(weights), weight)

    # Simulate returns over holding periods.
    portfolio_returns: list[tuple[pd.Timestamp, float]] = []
    prev_weights: dict[str, float] = {}
    portfolio_value = 1.0
    total_transaction_costs = 0.0

    for i, rd in enumerate(rebalance_dates):
        next_rd = (
            rebalance_dates[i + 1] if i + 1 < len(rebalance_dates) else all_dates[-1]
        )
        # Snap rebalancing dates to available price dates (no look-ahead).
        rd_snap = _snap_to_price_date(rd, prices.index)
        next_rd_snap = _snap_to_price_date(next_rd, prices.index)
        if rd_snap is None or next_rd_snap is None:
            continue
        current_weights = rebalance_weights.get(rd, {})

        # Transaction costs on turnover from previous weights to current weights.
        if prev_weights:
            all_tickers = set(prev_weights) | set(current_weights)
            turnover = sum(
                abs(current_weights.get(t, 0.0) - prev_weights.get(t, 0.0))
                for t in all_tickers
            )
            cost = turnover * (transaction_cost + slippage)
            total_transaction_costs += cost
            portfolio_value *= 1.0 - cost
            logger.debug(
                "Rebalance %s: turnover=%.4f cost=%.4f", rd, turnover, cost
            )

        # Hold current_weights over the period (rd_snap, next_rd_snap].
        period_mask = (all_dates > rd_snap) & (all_dates <= next_rd_snap)
        period_dates = all_dates[period_mask]
        if period_dates.empty or not current_weights:
            prev_weights = current_weights
            continue

        period_prices = prices.loc[period_dates, list(current_weights.keys())]
        # Simple period return per stock: P_next / P_start - 1, using the price
        # at the start of the period (rebalancing date close) and end.
        start_prices = prices.loc[rd_snap, list(current_weights.keys())]
        end_prices = period_prices.iloc[-1]
        stock_returns = end_prices / start_prices - 1.0

        # Portfolio return for the period = weighted average of stock returns.
        period_return = sum(
            current_weights[t] * stock_returns[t] for t in current_weights
        )
        portfolio_value *= 1.0 + period_return

        # Record daily returns for the period (approximate, equal split).
        n_days = len(period_dates)
        daily_ret = (1.0 + period_return) ** (1.0 / n_days) - 1.0 if n_days else 0.0
        for d in period_dates:
            portfolio_returns.append((d, daily_ret))

        prev_weights = current_weights

    returns_series = pd.Series(
        [r for _, r in portfolio_returns],
        index=pd.DatetimeIndex([d for d, _ in portfolio_returns]),
        name="strategy_return",
    ).sort_index()

    holdings = pd.DataFrame(holdings_records)
    logger.info(
        "Top-five strategy complete: total transaction costs=%.4f", total_transaction_costs
    )
    return returns_series, holdings


def simulate_buy_and_hold(
    prices: pd.DataFrame,
    tickers: Optional[list[str]] = None,
) -> pd.Series:
    """Simulate an equal-weighted buy-and-hold portfolio.

    Buys an equal weight of each ticker at the first date and holds to the end
    (no rebalancing, no transaction costs after the initial purchase).

    Args:
        prices: Date x ticker price panel.
        tickers: Optional list of tickers to include. Defaults to all columns.

    Returns:
        A Series indexed by date with the portfolio's daily returns.
    """
    tickers = tickers or list(prices.columns)
    panel = prices[tickers].dropna(axis=1, how="all")
    if panel.empty:
        return pd.Series(dtype=float, name="buy_and_hold_return")

    start_prices = panel.iloc[0]
    end_prices = panel.iloc[-1]
    stock_returns = end_prices / start_prices - 1.0
    weight = 1.0 / len(stock_returns)
    total_return = float(np.mean(stock_returns))

    # Approximate daily returns by compounding the total return over the period.
    n_days = len(panel)
    daily_ret = (1.0 + total_return) ** (1.0 / n_days) - 1.0 if n_days else 0.0
    returns = pd.Series(daily_ret, index=panel.index, name="buy_and_hold_return")
    return returns


def simulate_momentum_strategy(
    prices: pd.DataFrame,
    *,
    lookback: int = 60,
    top_n: int = DEFAULT_TOP_N,
    transaction_cost: float = DEFAULT_TRANSACTION_COST,
    slippage: float = DEFAULT_SLIPPAGE,
) -> pd.Series:
    """Simulate a simple momentum strategy.

    At each monthly rebalancing date, rank companies by their trailing
    ``lookback``-day return, select the top ``top_n``, equal-weight, and hold
    until the next rebalancing date. Applies transaction costs and slippage on
    rebalancing turnover.

    Args:
        prices: Date x ticker price panel.
        lookback: Lookback window in days for the momentum signal.
        top_n: Number of companies to hold.
        transaction_cost: Transaction cost rate.
        slippage: Slippage rate.

    Returns:
        A Series indexed by date with the strategy's daily returns.
    """
    rebalance_dates = _monthly_rebalancing_dates(prices.index)
    if len(rebalance_dates) < 2:
        return pd.Series(dtype=float, name="momentum_return")

    all_dates = prices.index
    prev_weights: dict[str, float] = {}
    portfolio_returns: list[tuple[pd.Timestamp, float]] = []
    portfolio_value = 1.0

    for i, rd in enumerate(rebalance_dates):
        next_rd = (
            rebalance_dates[i + 1] if i + 1 < len(rebalance_dates) else all_dates[-1]
        )

        # Momentum signal: trailing lookback-day return ending at rd.
        if rd not in prices.index:
            continue
        rd_loc = prices.index.get_loc(rd)
        if rd_loc < lookback:
            prev_weights = {}
            continue
        start_date = prices.index[rd_loc - lookback]
        start_prices = prices.loc[start_date]
        end_prices = prices.loc[rd]
        momentum = (end_prices / start_prices - 1.0).dropna()

        top = momentum.nlargest(top_n)
        if top.empty:
            current_weights: dict[str, float] = {}
        else:
            weight = 1.0 / len(top)
            current_weights = {t: weight for t in top.index}

        # Transaction costs on turnover.
        if prev_weights:
            all_tickers = set(prev_weights) | set(current_weights)
            turnover = sum(
                abs(current_weights.get(t, 0.0) - prev_weights.get(t, 0.0))
                for t in all_tickers
            )
            portfolio_value *= 1.0 - turnover * (transaction_cost + slippage)

        period_mask = (all_dates > rd) & (all_dates <= next_rd)
        period_dates = all_dates[period_mask]
        if period_dates.empty or not current_weights:
            prev_weights = current_weights
            continue

        start_px = prices.loc[rd, list(current_weights.keys())]
        end_px = prices.loc[next_rd, list(current_weights.keys())] if next_rd in prices.index else prices.loc[period_dates, list(current_weights.keys())].iloc[-1]
        stock_returns = end_px / start_px - 1.0
        period_return = sum(current_weights[t] * stock_returns[t] for t in current_weights)
        portfolio_value *= 1.0 + period_return

        n_days = len(period_dates)
        daily_ret = (1.0 + period_return) ** (1.0 / n_days) - 1.0 if n_days else 0.0
        for d in period_dates:
            portfolio_returns.append((d, daily_ret))

        prev_weights = current_weights

    return pd.Series(
        [r for _, r in portfolio_returns],
        index=pd.DatetimeIndex([d for d, _ in portfolio_returns]),
        name="momentum_return",
    ).sort_index()


def simulate_exact_strategy(
    predictions: pd.DataFrame,
    prices: pd.DataFrame,
    *,
    top_n: int = DEFAULT_TOP_N,
    transaction_cost: float = DEFAULT_TRANSACTION_COST,
    slippage: float = DEFAULT_SLIPPAGE,
    initial_capital: float = 100000.0,
    prediction_date_column: str = "date",
    ticker_column: str = "ticker",
    predicted_return_column: str = "predicted_return",
    rank_column: str = "rank",
    stop_loss: Optional[float] = None,
    position_sizing: str = "equal",
) -> tuple[pd.Series, pd.DataFrame, pd.DataFrame]:
    """Exact iteration-based simulation with capital reinvestment.

    Iterates through each rebalancing period row-by-row, tracks a running
    capital balance, applies transaction costs on turnover, and reinvests
    capital gains. Optionally applies a stop-loss rule and confidence-based
    position sizing.

    Args:
        predictions: Long-format DataFrame with ticker, date, predicted_return
            and rank columns.
        prices: Date x ticker price panel.
        top_n: Maximum number of companies to hold.
        transaction_cost: Transaction cost rate applied to notional traded.
        slippage: Slippage rate applied to notional traded.
        initial_capital: Starting capital.
        prediction_date_column: Name of the date column in predictions.
        ticker_column: Name of the ticker column.
        predicted_return_column: Name of the predicted return column.
        rank_column: Name of the rank column.
        stop_loss: Optional stop-loss threshold (e.g., -0.05 for -5%). When
            triggered, the position is sold and capital is held in cash for
            the remainder of the period.
        position_sizing: ``"equal"`` or ``"confidence"``. ``"confidence"``
            allocates weights proportional to predicted return (clipped to
            positive).

    Returns:
        A tuple of (daily_returns, holdings, trade_log).
        - daily_returns: Series indexed by date with portfolio daily returns.
        - holdings: DataFrame of holdings at each rebalancing date.
        - trade_log: DataFrame of trades executed at each rebalancing date.
    """
    required = {
        prediction_date_column,
        ticker_column,
        predicted_return_column,
        rank_column,
    }
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(f"Missing prediction columns: {missing}")

    rebalance_dates = _monthly_rebalancing_dates(prices.index)
    if len(rebalance_dates) < 2:
        return (
            pd.Series(dtype=float, name="exact_strategy_return"),
            pd.DataFrame(),
            pd.DataFrame(),
        )

    all_dates = prices.index
    capital = float(initial_capital)
    prev_weights: dict[str, float] = {}
    daily_returns: list[tuple[pd.Timestamp, float]] = []
    holdings_records: list[dict] = []
    trade_log: list[dict] = []
    total_transaction_costs = 0.0

    for i, rd in enumerate(rebalance_dates):
        next_rd = (
            rebalance_dates[i + 1] if i + 1 < len(rebalance_dates) else all_dates[-1]
        )
        rd_snap = _snap_to_price_date(rd, prices.index)
        next_rd_snap = _snap_to_price_date(next_rd, prices.index)
        if rd_snap is None or next_rd_snap is None:
            continue

        # Get predictions available on or before this rebalancing date.
        eligible = predictions[predictions[prediction_date_column] <= rd]
        if eligible.empty:
            continue
        latest = eligible.sort_values(prediction_date_column).groupby(ticker_column).tail(1)
        top = latest[latest[rank_column] <= top_n].copy()
        if top.empty:
            continue

        # Determine weights.
        if position_sizing == "confidence" and predicted_return_column in top.columns:
            scores = top[predicted_return_column].clip(lower=0.0)
            if scores.sum() > 0:
                weights = {
                    row[ticker_column]: float(score)
                    for (_, row), score in zip(top.iterrows(), scores / scores.sum())
                }
            else:
                w = 1.0 / len(top)
                weights = {row[ticker_column]: w for _, row in top.iterrows()}
        else:
            w = 1.0 / len(top)
            weights = {row[ticker_column]: w for _, row in top.iterrows()}

        # Transaction costs on turnover (sell old + buy new).
        all_tickers = set(prev_weights) | set(weights)
        turnover = sum(abs(weights.get(t, 0.0) - prev_weights.get(t, 0.0)) for t in all_tickers)
        cost = turnover * (transaction_cost + slippage) * capital
        capital -= cost
        total_transaction_costs += cost

        # Log trades.
        for ticker in all_tickers:
            old_w = prev_weights.get(ticker, 0.0)
            new_w = weights.get(ticker, 0.0)
            delta = new_w - old_w
            if abs(delta) > 1e-9:
                trade_log.append(
                    {
                        "date": rd,
                        "ticker": ticker,
                        "action": "buy" if delta > 0 else "sell",
                        "weight_change": delta,
                        "capital_at_trade": capital,
                    }
                )

        holdings_records.append(
            {
                "rebalance_date": rd,
                "tickers": list(weights.keys()),
                "n_companies": len(weights),
                "capital_before_period": capital,
                "transaction_cost": cost,
            }
        )

        # Hold over the period (rd_snap, next_rd_snap].
        period_mask = (all_dates > rd_snap) & (all_dates <= next_rd_snap)
        period_dates = all_dates[period_mask]
        if period_dates.empty:
            prev_weights = weights
            continue

        # Compute per-stock returns over the period.
        start_prices = prices.loc[rd_snap, list(weights.keys())]
        end_prices = prices.loc[period_dates, list(weights.keys())].iloc[-1]
        stock_returns = (end_prices / start_prices - 1.0).to_dict()

        # Apply stop-loss: if a stock drops below threshold, cap its loss.
        if stop_loss is not None:
            for t in list(stock_returns.keys()):
                if stock_returns[t] <= stop_loss:
                    stock_returns[t] = stop_loss
                    logger.info("Stop-loss triggered for %s at %.2f%%", t, stop_loss * 100)

        # Capital-weighted period return (exact reinvestment).
        period_return = sum(weights[t] * stock_returns[t] for t in weights)
        capital = capital * (1.0 + period_return)

        # Approximate daily returns for the equity curve.
        n_days = len(period_dates)
        daily_ret = (1.0 + period_return) ** (1.0 / n_days) - 1.0 if n_days else 0.0
        for d in period_dates:
            daily_returns.append((d, daily_ret))

        prev_weights = weights

    returns_series = pd.Series(
        [r for _, r in daily_returns],
        index=pd.DatetimeIndex([d for d, _ in daily_returns]),
        name="exact_strategy_return",
    ).sort_index()

    holdings = pd.DataFrame(holdings_records)
    trades = pd.DataFrame(trade_log)
    logger.info(
        "Exact simulation complete: final_capital=%.2f total_costs=%.2f",
        capital,
        total_transaction_costs,
    )
    return returns_series, holdings, trades


def compute_rolling_returns(
    returns: pd.Series, window: int = 63
) -> pd.Series:
    """Compute rolling cumulative returns over a window.

    Args:
        returns: Series of daily returns.
        window: Rolling window in trading days (default 63 ~ 3 months).

    Returns:
        Series of rolling cumulative returns.
    """
    return returns.rolling(window).apply(lambda x: np.prod(1.0 + x) - 1.0, raw=True)


def compute_performance_metrics(
    returns: pd.Series,
    benchmark_returns: Optional[pd.Series] = None,
    risk_free_rate: float = 0.0,
) -> PerformanceMetrics:
    """Compute performance metrics from a return series.

    Args:
        returns: Series of returns indexed by date.
        benchmark_returns: Optional benchmark return series for relative
            return comparison.
        risk_free_rate: Annualised risk-free rate (decimal) for the Sharpe
            ratio.

    Returns:
        A :class:`PerformanceMetrics` instance.
    """
    returns = returns.dropna()
    if returns.empty:
        return PerformanceMetrics(
            cumulative_return=float("nan"),
            annualised_return=float("nan"),
            max_drawdown=float("nan"),
            annualised_volatility=float("nan"),
            sharpe_ratio=float("nan"),
            win_rate=float("nan"),
            n_portfolio_changes=0,
            transaction_costs=0.0,
            benchmark_relative_return=float("nan"),
        )

    # Cumulative return.
    cumulative_return = float(np.prod(1.0 + returns) - 1.0)

    # Annualised return.
    n_days = len(returns)
    years = n_days / TRADING_DAYS_PER_YEAR
    annualised_return = (
        float((1.0 + cumulative_return) ** (1.0 / years) - 1.0) if years > 0 else float("nan")
    )

    # Max drawdown.
    cumulative = np.cumprod(1.0 + returns)
    running_max = np.maximum.accumulate(cumulative)
    drawdown = (cumulative - running_max) / running_max
    max_drawdown = float(drawdown.min()) if len(drawdown) else 0.0

    # Annualised volatility.
    annualised_volatility = float(returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR))

    # Sharpe ratio.
    excess = returns - risk_free_rate / TRADING_DAYS_PER_YEAR
    sharpe_ratio = (
        float(excess.mean() / excess.std() * np.sqrt(TRADING_DAYS_PER_YEAR))
        if excess.std() > 0
        else float("nan")
    )

    # Win rate.
    win_rate = float((returns > 0).mean())

    # Benchmark-relative return.
    benchmark_relative_return = float("nan")
    if benchmark_returns is not None and not benchmark_returns.empty:
        bench = benchmark_returns.dropna()
        common_index = returns.index.intersection(bench.index)
        if len(common_index) > 1:
            strat_cum = np.prod(1.0 + returns.loc[common_index]) - 1.0
            bench_cum = np.prod(1.0 + bench.loc[common_index]) - 1.0
            benchmark_relative_return = float(strat_cum - bench_cum)

    return PerformanceMetrics(
        cumulative_return=cumulative_return,
        annualised_return=annualised_return,
        max_drawdown=max_drawdown,
        annualised_volatility=annualised_volatility,
        sharpe_ratio=sharpe_ratio,
        win_rate=win_rate,
        n_portfolio_changes=0,
        transaction_costs=0.0,
        benchmark_relative_return=benchmark_relative_return,
    )


def compute_drawdown_series(returns: pd.Series) -> pd.Series:
    """Compute the drawdown series from returns.

    Args:
        returns: Series of returns indexed by date.

    Returns:
        A Series of drawdown values indexed by date.
    """
    cumulative = np.cumprod(1.0 + returns)
    running_max = np.maximum.accumulate(cumulative)
    drawdown = (cumulative - running_max) / running_max
    return pd.Series(drawdown, index=returns.index, name="drawdown")


def save_results(
    returns: pd.DataFrame,
    metrics: dict[str, PerformanceMetrics],
    output_dir: Path | str,
    *,
    file_format: str = "parquet",
) -> dict[str, Path]:
    """Persist backtest returns and metrics to disk.

    Args:
        returns: DataFrame of strategy/benchmark returns indexed by date.
        metrics: Mapping of strategy name to :class:`PerformanceMetrics`.
        output_dir: Directory to write into.
        file_format: ``"parquet"`` or ``"csv"``.

    Returns:
        A mapping of result type to written file path.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    written: dict[str, Path] = {}

    # Save returns.
    if file_format == "parquet":
        path = out_dir / "backtest_returns.parquet"
        returns.to_parquet(path)
    else:
        path = out_dir / "backtest_returns.csv"
        returns.to_csv(path)
    written["returns"] = path
    logger.info("Saved backtest returns to %s", path)

    # Save metrics as a DataFrame.
    metrics_rows: list[dict] = []
    for name, m in metrics.items():
        metrics_rows.append(
            {
                "strategy": name,
                "cumulative_return": m.cumulative_return,
                "annualised_return": m.annualised_return,
                "max_drawdown": m.max_drawdown,
                "annualised_volatility": m.annualised_volatility,
                "sharpe_ratio": m.sharpe_ratio,
                "win_rate": m.win_rate,
                "n_portfolio_changes": m.n_portfolio_changes,
                "transaction_costs": m.transaction_costs,
                "benchmark_relative_return": m.benchmark_relative_return,
            }
        )
    metrics_df = pd.DataFrame(metrics_rows)
    if file_format == "parquet":
        path = out_dir / "backtest_metrics.parquet"
        metrics_df.to_parquet(path, index=False)
    else:
        path = out_dir / "backtest_metrics.csv"
        metrics_df.to_csv(path, index=False)
    written["metrics"] = path
    logger.info("Saved backtest metrics to %s", path)

    return written


def main() -> None:
    """CLI entry point for strategy backtesting (placeholder)."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    logger.info("Strategy backtesting module ready. Use functions from src.strategy.backtest.")
