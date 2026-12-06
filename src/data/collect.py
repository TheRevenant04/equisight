"""Historical market data collection for NSE-listed companies.

Downloads daily OHLCV data from Yahoo Finance for the configured universe of
NSE mid-cap and small-cap companies, persists raw datasets to Parquet/CSV, and
validates data coverage.
"""

from __future__ import annotations

import logging
from datetime import date
from pathlib import Path
from typing import Optional

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

# Universe of ~25 NSE mid-cap / small-cap companies across consumer goods,
# food processing, manufacturing, and packaging. Yahoo Finance uses the .NS
# suffix for NSE listings.
UNIVERSE: list[str] = [
    "TITAN.NS",
    "BALKRISIND.NS",
    "POLYCAB.NS",
    "KEI.NS",
    "SUPREMEIND.NS",
    "ASTRAL.NS",
    "CERA.NS",
    "KAJARIACER.NS",
    "CROMPTON.NS",
    "VOLTAS.NS",
    "WHIRLPOOL.NS",
    "ORIENTELEC.NS",
    "GREAVESCOT.NS",
    "EIHOTEL.NS",
    "INDIANHOTEL.NS",
    "ZEEL.NS",
    "PVRINOX.NS",
    "TATACONSUM.NS",
    "BRITANNIA.NS",
    "GODREJCP.NS",
    "DABUR.NS",
    "EMAMILTD.NS",
    "MARICO.NS",
    "COLPAL.NS",
    "JUBLFOOD.NS",
]

# Primary benchmark representing the mid-cap / small-cap universe.
BENCHMARK_TICKER: str = "^NSEMDCP50"

START_DATE: str = "2015-01-01"
END_DATE: str = "2025-12-31"

REQUIRED_COLUMNS: list[str] = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]


def download_prices(
    tickers: list[str],
    start: str,
    end: str,
    *,
    progress: bool = False,
) -> dict[str, pd.DataFrame]:
    """Download daily OHLCV data for each ticker.

    Each ticker is downloaded independently so that a failure for one symbol
    does not prevent the remaining symbols from being collected.

    Args:
        tickers: List of Yahoo Finance tickers (e.g. ``["TITAN.NS", "KEI.NS"]``).
        start: Start date in ``YYYY-MM-DD`` format.
        end: End date in ``YYYY-MM-DD`` format.
        progress: Whether to show the yfinance download progress bar.

    Returns:
        A mapping from ticker to its historical price DataFrame. Failed
        downloads are omitted and logged as errors.
    """
    results: dict[str, pd.DataFrame] = {}
    for ticker in tickers:
        try:
            logger.info("Downloading market data for %s (%s to %s)", ticker, start, end)
            df = yf.download(
                ticker,
                start=start,
                end=end,
                progress=progress,
                auto_adjust=False,
            )
            if df is None or df.empty:
                logger.warning("No data returned for %s", ticker)
                continue
            df = df.dropna(how="all")
            if df.empty:
                logger.warning("All rows empty for %s after dropping NaNs", ticker)
                continue
            results[ticker] = df
            logger.info("Downloaded %d rows for %s", len(df), ticker)
        except Exception as exc:  # pragma: no cover - network dependent
            logger.error("Failed to download data for %s: %s", ticker, exc)
    return results


def download_benchmark(
    ticker: str,
    start: str,
    end: str,
    *,
    progress: bool = False,
) -> Optional[pd.DataFrame]:
    """Download benchmark index data.

    Args:
        ticker: Yahoo Finance index ticker (e.g. ``^NSEMDCP50``).
        start: Start date in ``YYYY-MM-DD`` format.
        end: End date in ``YYYY-MM-DD`` format.
        progress: Whether to show the yfinance download progress bar.

    Returns:
        The benchmark price DataFrame, or ``None`` if the download failed.
    """
    results = download_prices([ticker], start, end, progress=progress)
    return results.get(ticker)


def save_raw_data(
    data: dict[str, pd.DataFrame],
    output_dir: Path | str,
    *,
    file_format: str = "parquet",
) -> dict[str, Path]:
    """Persist raw price DataFrames to disk.

    Each ticker is written to its own file named ``<TICKER>.parquet`` or
    ``<TICKER>.csv`` inside ``output_dir``.

    Args:
        data: Mapping from ticker to price DataFrame.
        output_dir: Directory to write raw files into.
        file_format: ``"parquet"`` or ``"csv"``.

    Returns:
        A mapping from ticker to the written file path.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    written: dict[str, Path] = {}
    for ticker, df in data.items():
        safe_name = ticker.replace(".", "_")
        if file_format == "parquet":
            path = out_dir / f"{safe_name}.parquet"
            df.to_parquet(path)
        elif file_format == "csv":
            path = out_dir / f"{safe_name}.csv"
            df.to_csv(path)
        else:  # pragma: no cover - defensive
            raise ValueError(f"Unsupported file format: {file_format!r}")
        written[ticker] = path
        logger.info("Saved raw data for %s to %s", ticker, path)
    return written


def validate_coverage(
    data: dict[str, pd.DataFrame],
    tickers: list[str],
    *,
    min_rows: int = 100,
) -> dict[str, dict[str, object]]:
    """Validate data coverage for each ticker.

    Args:
        data: Mapping from ticker to price DataFrame.
        tickers: Expected list of tickers.
        min_rows: Minimum number of rows required for a ticker to pass.

    Returns:
        A mapping from ticker to a validation report containing row count,
        date range, missing-column flags, and a ``passed`` boolean.
    """
    reports: dict[str, dict[str, object]] = {}
    for ticker in tickers:
        report: dict[str, object] = {
            "ticker": ticker,
            "present": ticker in data,
            "row_count": 0,
            "start_date": None,
            "end_date": None,
            "missing_columns": [],
            "passed": False,
        }
        if ticker not in data:
            report["missing_columns"] = list(REQUIRED_COLUMNS)
            reports[ticker] = report
            logger.warning("Missing data for %s", ticker)
            continue

        df = data[ticker]
        report["row_count"] = int(len(df))
        report["start_date"] = str(df.index.min().date())
        report["end_date"] = str(df.index.max().date())

        missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
        report["missing_columns"] = missing

        report["passed"] = (
            len(df) >= min_rows
            and not missing
        )
        reports[ticker] = report

        if report["passed"]:
            logger.info(
                "Validation passed for %s: %d rows, %s to %s",
                ticker,
                len(df),
                report["start_date"],
                report["end_date"],
            )
        else:
            logger.warning(
                "Validation failed for %s: rows=%d missing=%s",
                ticker,
                len(df),
                missing,
            )
    return reports


def collect_market_data(
    *,
    universe: Optional[list[str]] = None,
    start: str = START_DATE,
    end: str = END_DATE,
    output_dir: Path | str = "data/raw",
    file_format: str = "parquet",
    download_benchmark_data: bool = True,
) -> dict[str, object]:
    """Run the full market data collection pipeline.

    Downloads prices for every ticker in the universe, optionally downloads the
    benchmark index, persists raw files, and validates coverage.

    Args:
        universe: Tickers to collect. Defaults to ``UNIVERSE``.
        start: Start date in ``YYYY-MM-DD`` format.
        end: End date in ``YYYY-MM-DD`` format.
        output_dir: Directory for raw output files.
        file_format: ``"parquet"`` or ``"csv"``.
        download_benchmark_data: Whether to also fetch the benchmark index.

    Returns:
        A summary dict with keys ``data``, ``files``, ``validation``, and
        ``benchmark``.
    """
    tickers = universe if universe is not None else UNIVERSE

    data = download_prices(tickers, start, end)
    files = save_raw_data(data, output_dir, file_format=file_format)
    validation = validate_coverage(data, tickers)

    benchmark = None
    if download_benchmark_data:
        benchmark = download_benchmark(BENCHMARK_TICKER, start, end)
        if benchmark is not None:
            benchmark_files = save_raw_data(
                {BENCHMARK_TICKER: benchmark},
                output_dir,
                file_format=file_format,
            )
            logger.info("Benchmark saved to %s", list(benchmark_files.values())[0])

    passed = sum(1 for r in validation.values() if r["passed"])
    logger.info(
        "Collection complete: %d/%d tickers passed validation",
        passed,
        len(tickers),
    )

    return {
        "data": data,
        "files": files,
        "validation": validation,
        "benchmark": benchmark,
    }


def main() -> None:
    """CLI entry point for data collection."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    collect_market_data()


if __name__ == "__main__":
    main()
