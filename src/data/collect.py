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


def _raw_file_path(output_dir: Path | str, ticker: str, *, file_format: str) -> Path:
    """Return the filesystem path for a ticker's raw data file."""
    safe_name = ticker.replace(".", "_")
    suffix = ".parquet" if file_format == "parquet" else ".csv"
    return Path(output_dir) / f"{safe_name}{suffix}"


def load_existing_raw_data(
    output_dir: Path | str,
    tickers: list[str],
    *,
    file_format: str = "parquet",
) -> dict[str, pd.DataFrame]:
    """Load existing raw price files from disk (file regime).

    No network calls are made. Missing files are silently skipped and logged.

    Args:
        output_dir: Directory containing raw files.
        tickers: List of tickers to load.
        file_format: ``"parquet"`` or ``"csv"``.

    Returns:
        A mapping from ticker to its price DataFrame.
    """
    out_dir = Path(output_dir)
    data: dict[str, pd.DataFrame] = {}
    for ticker in tickers:
        path = _raw_file_path(out_dir, ticker, file_format=file_format)
        if not path.exists():
            logger.warning("No existing raw file for %s at %s", ticker, path)
            continue
        try:
            if file_format == "parquet":
                df = pd.read_parquet(path)
            else:
                df = pd.read_csv(path, index_col=0, parse_dates=True)
            df.index = pd.to_datetime(df.index)
            if df.index.tz is not None:
                df.index = df.index.tz_localize(None)
            df = df.sort_index()
            data[ticker] = df
            logger.info("Loaded %d existing rows for %s from %s", len(df), ticker, path)
        except Exception as exc:  # pragma: no cover - filesystem dependent
            logger.error("Failed to load existing data for %s: %s", ticker, exc)
    return data


def last_date_per_ticker(
    output_dir: Path | str,
    tickers: list[str],
    *,
    file_format: str = "parquet",
) -> dict[str, object]:
    """Return the last available date per ticker from existing raw files.

    Args:
        output_dir: Directory containing raw files.
        tickers: List of tickers.
        file_format: ``"parquet"`` or ``"csv"``.

    Returns:
        A mapping from ticker to its last date (a ``Timestamp``) or ``None``
        if no file exists.
    """
    data = load_existing_raw_data(output_dir, tickers, file_format=file_format)
    return {ticker: (df.index.max() if len(df) else None) for ticker, df in data.items()}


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
    mode: str = "download",
    incremental: bool = False,
) -> dict[str, object]:
    """Run the full market data collection pipeline.

    Supports two operating regimes:

    * ``mode="download"`` (default): full refresh from Yahoo Finance for every
      ticker in the universe.
    * ``mode="file"``: load existing raw files from disk only; no network
      calls are made. Use this to replicate results without re-downloading data.

    When ``incremental=True`` (only meaningful with ``mode="download"``), only
    observations newer than the last stored date per ticker are fetched and
    appended to the existing files, avoiding redundant downloads.

    Args:
        universe: Tickers to collect. Defaults to ``UNIVERSE``.
        start: Start date in ``YYYY-MM-DD`` format.
        end: End date in ``YYYY-MM-DD`` format.
        output_dir: Directory for raw output files.
        file_format: ``"parquet"`` or ``"csv"``.
        download_benchmark_data: Whether to also fetch the benchmark index.
        mode: ``"download"`` or ``"file"``.
        incremental: Whether to incrementally update existing files with new
            observations only.

    Returns:
        A summary dict with keys ``data``, ``files``, ``validation``, ``mode``,
        ``incremental`` and ``benchmark``.
    """
    if mode not in ("download", "file"):
        raise ValueError(f"Invalid mode: {mode!r}; expected 'download' or 'file'")

    tickers = universe if universe is not None else UNIVERSE
    out_dir = Path(output_dir)

    # ------------------------------------------------------------------
    # Regime 1: file — load from disk only, no network calls.
    # ------------------------------------------------------------------
    if mode == "file":
        data = load_existing_raw_data(out_dir, tickers, file_format=file_format)
        validation = validate_coverage(data, tickers)
        benchmark = None
        if download_benchmark_data:
            benchmark_df = load_existing_raw_data(
                out_dir, [BENCHMARK_TICKER], file_format=file_format
            )
            benchmark = benchmark_df.get(BENCHMARK_TICKER)
        passed = sum(1 for r in validation.values() if r["passed"])
        logger.info(
            "File regime complete: %d/%d tickers loaded from disk",
            passed,
            len(tickers),
        )
        return {
            "data": data,
            "files": {},
            "validation": validation,
            "mode": "file",
            "incremental": False,
            "benchmark": benchmark,
        }

    # ------------------------------------------------------------------
    # Regime 2: download — fetch from Yahoo Finance.
    # ------------------------------------------------------------------
    # Determine the incremental start date per ticker when incremental=True.
    incremental_starts: dict[str, str] = {}
    if incremental:
        last_dates = last_date_per_ticker(out_dir, tickers, file_format=file_format)
        for ticker, last_date in last_dates.items():
            if last_date is not None:
                # Start fetching the day after the last stored date to avoid
                # duplicating the most recent observation.
                next_day = (pd.Timestamp(last_date) + pd.Timedelta(days=1)).strftime(
                    "%Y-%m-%d"
                )
                incremental_starts[ticker] = next_day

    data: dict[str, pd.DataFrame] = {}
    for ticker in tickers:
        ticker_start = incremental_starts.get(ticker, start)
        try:
            logger.info(
                "Downloading market data for %s (%s to %s) incremental=%s",
                ticker,
                ticker_start,
                end,
                bool(incremental_starts.get(ticker)),
            )
            df = yf.download(
                ticker,
                start=ticker_start,
                end=end,
                progress=False,
                auto_adjust=False,
            )
            if df is None or df.empty:
                logger.warning("No data returned for %s", ticker)
                continue
            df = df.dropna(how="all")
            if df.empty:
                logger.warning("All rows empty for %s after dropping NaNs", ticker)
                continue

            # Incremental: merge with existing data and de-duplicate.
            if incremental:
                existing = load_existing_raw_data(
                    out_dir, [ticker], file_format=file_format
                ).get(ticker)
                if existing is not None and len(existing):
                    df = pd.concat([existing, df])
                    df = df[~df.index.duplicated(keep="last")]
                    df = df.sort_index()

            data[ticker] = df
            logger.info("Downloaded %d rows for %s", len(df), ticker)
        except Exception as exc:  # pragma: no cover - network dependent
            logger.error("Failed to download data for %s: %s", ticker, exc)

    files = save_raw_data(data, out_dir, file_format=file_format)
    validation = validate_coverage(data, tickers)

    benchmark = None
    if download_benchmark_data:
        bench_start = incremental_starts.get(BENCHMARK_TICKER, start)
        benchmark = download_benchmark(BENCHMARK_TICKER, bench_start, end)
        if benchmark is not None:
            # Incremental merge for benchmark too.
            if incremental:
                existing = load_existing_raw_data(
                    out_dir, [BENCHMARK_TICKER], file_format=file_format
                ).get(BENCHMARK_TICKER)
                if existing is not None and len(existing):
                    benchmark = pd.concat([existing, benchmark])
                    benchmark = benchmark[~benchmark.index.duplicated(keep="last")]
                    benchmark = benchmark.sort_index()
            benchmark_files = save_raw_data(
                {BENCHMARK_TICKER: benchmark},
                out_dir,
                file_format=file_format,
            )
            logger.info(
                "Benchmark saved to %s", list(benchmark_files.values())[0]
            )

    passed = sum(1 for r in validation.values() if r["passed"])
    logger.info(
        "Collection complete: %d/%d tickers passed validation (mode=%s, incremental=%s)",
        passed,
        len(tickers),
        mode,
        incremental,
    )

    return {
        "data": data,
        "files": files,
        "validation": validation,
        "mode": "download",
        "incremental": incremental,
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
