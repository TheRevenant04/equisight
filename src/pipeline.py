"""Consolidated pipeline entry point for the Equisight project.

Chains the end-to-end workflow:
    1. Data collection   (src.data.collect)
    2. Data preparation  (src.data.prepare)
    3. Feature building  (src.features.build)
    4. Model training    (src.models.train)
    5. Prediction        (src.models.predict)
    6. Strategy backtest (src.strategy.backtest)

Executable via ``python -m src.pipeline`` with subcommands for each stage
or ``run`` to execute the full pipeline sequentially.
"""

from __future__ import annotations

import argparse
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"


def _setup_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format=LOG_FORMAT,
    )


# ---------------------------------------------------------------------------
# Stage runners (imported lazily to keep startup fast)
# ---------------------------------------------------------------------------


def run_collect(
    *,
    universe: Optional[list[str]] = None,
    start: str = "2015-01-01",
    end: str = "2025-12-31",
    output_dir: Path | str = "data/raw",
    file_format: str = "parquet",
    download_benchmark: bool = True,
    mode: str = "download",
    incremental: bool = False,
) -> None:
    """Run the data collection stage.

    Supports two operating regimes:

    * ``mode="download"`` (default): full refresh from Yahoo Finance.
    * ``mode="file"``: load existing raw files from disk only; no network calls.

    When ``incremental=True`` (only meaningful with ``mode="download"``), only
    observations newer than the last stored date per ticker are fetched and
    appended to existing files.
    """
    from src.data.collect import collect_market_data

    collect_market_data(
        universe=universe,
        start=start,
        end=end,
        output_dir=output_dir,
        file_format=file_format,
        download_benchmark_data=download_benchmark,
        mode=mode,
        incremental=incremental,
    )


def run_collect_nse(
    *,
    universe: Optional[list[str]] = None,
    output_dir: Path | str = "data/raw/nse",
    file_format: str = "parquet",
    include_equity_info: bool = True,
    include_fii_dii: bool = True,
    include_deals: bool = True,
    include_delivery: bool = True,
    incremental: bool = False,
) -> None:
    """Run the NSE India data collection stage.

    Collects equity info, FII/DII activity, bulk/block deals and delivery
    data from NSE India via ``nsepython`` and persists artefacts to
    ``output_dir``.

    When ``incremental=True``, existing artefacts are loaded and new
    observations are appended (de-duplicated) instead of being overwritten.
    """
    from src.data.collect_nse import collect_nse_data

    collect_nse_data(
        universe=universe,
        output_dir=output_dir,
        file_format=file_format,
        include_equity_info=include_equity_info,
        include_fii_dii=include_fii_dii,
        include_deals=include_deals,
        include_delivery=include_delivery,
        incremental=incremental,
    )


def run_prepare(
    *,
    input_dir: Path | str = "data/raw",
    output_dir: Path | str = "data/processed",
    file_format: str = "parquet",
) -> None:
    """Run the data preparation stage.

    Reads raw price files from ``input_dir``, cleans them, and writes the
    cleaned datasets to ``output_dir``.
    """
    from pathlib import Path

    from src.data.prepare import clean_price_data, load_raw_price

    in_dir = Path(input_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_files = sorted(in_dir.glob("*.parquet")) + sorted(in_dir.glob("*.csv"))
    if not raw_files:
        logger.warning("No raw price files found in %s", in_dir)
        return

    for raw_file in raw_files:
        ticker = raw_file.stem.replace("_", ".")
        df = load_raw_price(raw_file, ticker)
        cleaned = clean_price_data(df, ticker=ticker)
        out_file = out_dir / raw_file.name
        if file_format == "parquet":
            cleaned.to_parquet(out_file)
        else:
            cleaned.to_csv(out_file)
        logger.info("Prepared %s -> %s", raw_file.name, out_file)


def run_features(
    *,
    input_dir: Path | str = "data/processed",
    output_dir: Path | str = "data/processed",
    file_format: str = "parquet",
    include_target: bool = True,
) -> None:
    """Run the feature building stage.

    Reads cleaned price files, builds features (price-based, technical,
    fundamental, market-attention) plus the forward-return target, and writes
    feature datasets to ``output_dir``.
    """
    from pathlib import Path

    from src.features.build import build_features, save_features

    in_dir = Path(input_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    clean_files = sorted(in_dir.glob("*_clean.parquet")) + sorted(
        in_dir.glob("*.parquet")
    )
    # Avoid double-processing feature files.
    clean_files = [f for f in clean_files if "_features" not in f.name]
    clean_files += sorted(in_dir.glob("*.csv"))
    clean_files = [f for f in clean_files if "_features" not in f.name]

    if not clean_files:
        logger.warning("No cleaned price files found in %s", in_dir)
        return

    for clean_file in clean_files:
        ticker = clean_file.stem.replace("_", "").replace("_features", "")
        # Remove possible _clean suffix
        if ticker.endswith("_clean"):
            ticker = ticker[: -len("_clean")]
        df = (
            __import__("pandas").read_parquet(clean_file)
            if clean_file.suffix == ".parquet"
            else __import__("pandas").read_csv(clean_file, index_col=0, parse_dates=True)
        )
        features = build_features(df, include_target=include_target)
        save_features(features, out_dir, ticker, file_format=file_format)


def run_train(
    *,
    input_dir: Path | str = "data/processed",
    model_output_dir: Path | str = "models",
    target_column: str = "target_20d",
    date_column: str = "date",
    train_frac: float = 0.6,
    val_frac: float = 0.2,
    selection_metric: str = "rank_correlation",
) -> None:
    """Run the model training stage.

    Combines all feature files into a single panel, splits chronologically,
    trains candidate models, selects the best on validation data, evaluates on
    the untouched test set, and persists the selected model artefact.
    """
    from pathlib import Path

    import pandas as pd

    from src.models.train import train_pipeline

    in_dir = Path(input_dir)
    feature_files = sorted(in_dir.glob("*_features.parquet")) + sorted(
        in_dir.glob("*_features.csv")
    )
    if not feature_files:
        logger.warning("No feature files found in %s", in_dir)
        return

    frames: list[pd.DataFrame] = []
    for f in feature_files:
        ticker = f.stem.replace("_features", "").replace("_", ".")
        df = (
            pd.read_parquet(f)
            if f.suffix == ".parquet"
            else pd.read_csv(f, index_col=0, parse_dates=True)
        )
        df = df.copy()
        df["ticker"] = ticker
        df["date"] = df.index
        frames.append(df.reset_index(drop=True))

    panel = pd.concat(frames, ignore_index=True)
    train_pipeline(
        panel,
        feature_columns=[c for c in panel.columns if c not in {"ticker", "date", target_column, "is_suspended"}],
        target_column=target_column,
        date_column=date_column,
        train_frac=train_frac,
        val_frac=val_frac,
        selection_metric=selection_metric,
        model_output_dir=model_output_dir,
    )


def run_predict(
    *,
    model_path: Path | str = "models/random_forest.joblib",
    input_dir: Path | str = "data/processed",
    output_dir: Path | str = "data/predictions",
    top_n: Optional[int] = None,
    file_format: str = "parquet",
) -> None:
    """Run the prediction stage.

    Loads the fitted model, generates predictions on the latest feature data,
    ranks companies, and saves predictions with a timestamp.
    """
    from pathlib import Path

    import pandas as pd

    from src.models.predict import predict_pipeline

    model_path = Path(model_path)
    if not model_path.exists():
        # Try to find any joblib model in the models directory.
        models_dir = model_path.parent
        joblib_files = list(models_dir.glob("*.joblib")) if models_dir.exists() else []
        if not joblib_files:
            logger.error("No model artefact found at %s", model_path)
            return
        model_path = sorted(joblib_files)[-1]
        logger.info("Using latest model artefact: %s", model_path)

    in_dir = Path(input_dir)
    feature_files = sorted(in_dir.glob("*_features.parquet")) + sorted(
        in_dir.glob("*_features.csv")
    )
    if not feature_files:
        logger.warning("No feature files found in %s", in_dir)
        return

    frames: list[pd.DataFrame] = []
    for f in feature_files:
        ticker = f.stem.replace("_features", "").replace("_", ".")
        df = (
            pd.read_parquet(f)
            if f.suffix == ".parquet"
            else pd.read_csv(f, index_col=0, parse_dates=True)
        )
        df = df.copy()
        df["ticker"] = ticker
        df["date"] = df.index
        frames.append(df.reset_index(drop=True))

    panel = pd.concat(frames, ignore_index=True)
    predict_pipeline(
        model_path,
        panel,
        output_dir=output_dir,
        top_n=top_n,
        file_format=file_format,
    )


def run_backtest(
    *,
    predictions_dir: Path | str = "data/predictions",
    prices_dir: Path | str = "data/processed",
    output_dir: Path | str = "data/predictions",
    top_n: int = 5,
    transaction_cost: float = 0.001,
    slippage: float = 0.0005,
) -> None:
    """Run the strategy backtesting stage.

    Loads ranked predictions and price panels, simulates the top-five strategy
    plus buy-and-hold and momentum benchmarks, computes performance metrics,
    and saves results.
    """
    from pathlib import Path

    import pandas as pd

    from src.strategy.backtest import (
        _to_price_panel,
        compute_performance_metrics,
        simulate_buy_and_hold,
        simulate_exact_strategy,
        simulate_momentum_strategy,
        simulate_top_five_strategy,
        save_results,
    )

    pred_dir = Path(predictions_dir)
    pred_files = sorted(pred_dir.glob("predictions*.parquet")) + sorted(
        pred_dir.glob("predictions*.csv")
    )
    if not pred_files:
        logger.warning("No prediction files found in %s", pred_dir)
        return

    # Use the latest predictions file.
    pred_file = pred_files[-1]
    logger.info("Using predictions: %s", pred_file)
    preds = (
        pd.read_parquet(pred_file)
        if pred_file.suffix == ".parquet"
        else pd.read_csv(pred_file, parse_dates=["date"])
    )

    # Build price panel from processed data.
    price_dir = Path(prices_dir)
    price_files = sorted(price_dir.glob("*.parquet")) + sorted(
        price_dir.glob("*.csv")
    )
    price_files = [f for f in price_files if "_features" not in f.name]
    if not price_files:
        logger.warning("No price files found in %s", price_dir)
        return

    frames: list[pd.DataFrame] = []
    for f in price_files:
        df = (
            pd.read_parquet(f)
            if f.suffix == ".parquet"
            else pd.read_csv(f, index_col=0, parse_dates=True)
        )
        ticker = f.stem.replace("_", ".")
        df = df.copy()
        df["ticker"] = ticker
        df["date"] = df.index
        frames.append(df.reset_index(drop=True))

    long_panel = pd.concat(frames, ignore_index=True)
    price_panel = _to_price_panel(long_panel)

    # Run strategies.
    strategy_rets, holdings = simulate_top_five_strategy(
        preds,
        price_panel,
        top_n=top_n,
        transaction_cost=transaction_cost,
        slippage=slippage,
    )
    bh_rets = simulate_buy_and_hold(price_panel)
    mom_rets = simulate_momentum_strategy(price_panel, top_n=top_n)

    # Advanced risk-managed simulation: capital reinvestment + stop-loss.
    exact_rets, exact_holdings, trades = simulate_exact_strategy(
        preds,
        price_panel,
        top_n=top_n,
        transaction_cost=transaction_cost,
        slippage=slippage,
        stop_loss=-0.10,
        position_sizing="equal",
    )

    # Align all returns to a common index.
    common_index = strategy_rets.index.intersection(bh_rets.index).intersection(
        mom_rets.index
    ).intersection(exact_rets.index)
    combined = pd.DataFrame(
        {
            "strategy": strategy_rets.reindex(common_index),
            "exact_strategy": exact_rets.reindex(common_index),
            "buy_and_hold": bh_rets.reindex(common_index),
            "momentum": mom_rets.reindex(common_index),
        }
    ).dropna()

    # Compute metrics.
    metrics: dict[str, object] = {}
    for col in combined.columns:
        bench = combined["buy_and_hold"] if col != "buy_and_hold" else None
        metrics[col] = compute_performance_metrics(
            combined[col], benchmark_returns=bench
        )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    holdings_path = out_dir / "holdings.parquet"
    holdings.to_parquet(holdings_path, index=False)
    logger.info("Saved holdings to %s", holdings_path)

    exact_holdings_path = out_dir / "exact_holdings.parquet"
    exact_holdings.to_parquet(exact_holdings_path, index=False)
    logger.info("Saved exact-simulation holdings to %s", exact_holdings_path)

    trades_path = out_dir / "trades.parquet"
    trades.to_parquet(trades_path, index=False)
    logger.info("Saved exact-simulation trade log to %s", trades_path)

    save_results(combined, metrics, out_dir)

    # Log summary.
    for name, m in metrics.items():
        logger.info(
            "%s: cumulative=%.4f annualised=%.4f sharpe=%.3f maxdd=%.3f",
            name,
            m.cumulative_return,
            m.annualised_return,
            m.sharpe_ratio,
            m.max_drawdown,
        )


def run_all(
    *,
    universe: Optional[list[str]] = None,
    start: str = "2015-01-01",
    end: str = "2025-12-31",
    top_n: int = 5,
    transaction_cost: float = 0.001,
    slippage: float = 0.0005,
    mode: str = "download",
    incremental: bool = False,
) -> None:
    """Run the complete end-to-end pipeline.

    Executes collect -> prepare -> features -> train -> predict -> backtest
    sequentially.

    The ``mode`` and ``incremental`` toggles are forwarded to the data
    collection stage, so the full pipeline can run in file regime (fast
    replication from cached data) or download regime (fetch latest data),
    with optional incremental append-only updates.
    """
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    logger.info("Starting full pipeline run at %s", timestamp)

    run_collect(
        universe=universe,
        start=start,
        end=end,
        mode=mode,
        incremental=incremental,
    )
    run_prepare()
    run_features(include_target=True)
    run_train()
    run_predict(top_n=top_n)
    run_backtest(top_n=top_n, transaction_cost=transaction_cost, slippage=slippage)

    logger.info("Full pipeline run complete at %s", timestamp)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Equisight end-to-end pipeline"
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Enable debug logging"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    collect_p = sub.add_parser("collect", help="Collect market data")
    collect_p.add_argument(
        "--mode",
        choices=["download", "file"],
        default="download",
        help="Data collection regime: download from sources or load from disk",
    )
    collect_p.add_argument(
        "--incremental",
        action="store_true",
        help="Incrementally update existing data files with new observations only",
    )

    collect_nse_p = sub.add_parser(
        "collect-nse", help="Collect NSE India market-structure data"
    )
    collect_nse_p.add_argument(
        "--incremental",
        action="store_true",
        help="Append new observations to existing artefacts instead of overwriting",
    )

    sub.add_parser("prepare", help="Clean and prepare data")
    sub.add_parser("features", help="Build features and target")
    sub.add_parser("train", help="Train predictive models")
    sub.add_parser("predict", help="Generate predictions")
    sub.add_parser("backtest", help="Run strategy backtest")

    run_p = sub.add_parser("run", help="Run the full pipeline")
    run_p.add_argument(
        "--mode",
        choices=["download", "file"],
        default="download",
        help="Data collection regime: download from sources or load from disk",
    )
    run_p.add_argument(
        "--incremental",
        action="store_true",
        help="Incrementally update existing data files with new observations only",
    )

    return parser


def main(argv: Optional[list[str]] = None) -> None:
    """CLI entry point for the consolidated pipeline."""
    parser = build_parser()
    args = parser.parse_args(argv)

    _setup_logging(verbose=getattr(args, "verbose", False))

    command = args.command
    if command == "collect":
        run_collect(
            mode=getattr(args, "mode", "download"),
            incremental=getattr(args, "incremental", False),
        )
    elif command == "collect-nse":
        run_collect_nse(
            incremental=getattr(args, "incremental", False),
        )
    elif command == "run":
        run_all(
            mode=getattr(args, "mode", "download"),
            incremental=getattr(args, "incremental", False),
        )
    elif command == "prepare":
        run_prepare()
    elif command == "features":
        run_features()
    elif command == "train":
        run_train()
    elif command == "predict":
        run_predict()
    elif command == "backtest":
        run_backtest()
    else:  # pragma: no cover - argparse handles unknown commands
        parser.error(f"Unknown command: {command}")


if __name__ == "__main__":
    main()
