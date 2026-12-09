"""NSE India data collection via nsepython.

Collects market-structure and fundamental data from NSE India's public
endpoints using the ``nsepython`` package. This is a third data source that
complements yfinance (market prices) and the CSV-based fundamentals loader
in :mod:`src.data.fundamentals`.

Endpoints fetched:

* Equity quote / basic info per symbol (last price, market cap, etc.)
* FII/DII trading activity (net buy/sell in crores)
* Bulk and block deals (market-attention proxy)
* Delivery quantity data (market-attention proxy)

All functions degrade gracefully when NSE endpoints are unreachable or return
empty data, so the pipeline can continue without NSE data.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Optional

import pandas as pd

try:
    from nsepython import Nse
except ImportError:  # pragma: no cover - optional dependency
    Nse = None

logger = logging.getLogger(__name__)

# Default delay (seconds) between NSE requests to respect rate limits.
REQUEST_DELAY_SECONDS: float = 1.0
# Maximum retries for transient NSE failures.
MAX_RETRIES: int = 3


def _sleep(delay: float = REQUEST_DELAY_SECONDS) -> None:
    """Sleep between requests to respect NSE rate limits."""
    time.sleep(delay)


def _retry(func, *args, **kwargs):
    """Call ``func`` with retries and exponential backoff.

    Returns ``None`` if every attempt fails, so callers can degrade
    gracefully instead of crashing the pipeline.
    """
    last_exc: Optional[Exception] = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return func(*args, **kwargs)
        except Exception as exc:  # pragma: no cover - network dependent
            last_exc = exc
            logger.warning(
                "NSE request attempt %d/%d failed: %s", attempt, MAX_RETRIES, exc
            )
            if attempt < MAX_RETRIES:
                time.sleep(REQUEST_DELAY_SECONDS * attempt)
    logger.error("NSE request failed after %d attempts: %s", MAX_RETRIES, last_exc)
    return None


def _to_dataframe(payload: object, default_columns: Optional[list[str]] = None) -> pd.DataFrame:
    """Normalise an NSE API payload into a DataFrame.

    Handles dicts, lists of dicts, and already-DataFrame inputs. Empty or
    unparseable payloads yield an empty DataFrame with the optional default
    columns.
    """
    if payload is None:
        return pd.DataFrame(columns=default_columns or [])
    if isinstance(payload, pd.DataFrame):
        return payload.copy()
    if isinstance(payload, dict):
        payload = [payload]
    if isinstance(payload, list):
        if not payload:
            return pd.DataFrame(columns=default_columns or [])
        return pd.DataFrame(payload)
    logger.warning("Unparseable NSE payload type: %s", type(payload).__name__)
    return pd.DataFrame(columns=default_columns or [])


def _load_existing_df(
    out_dir: Path, name: str, *, file_format: str
) -> pd.DataFrame:
    """Load an existing NSE artefact from disk, or return an empty DataFrame.

    Used by incremental mode so new observations can be appended to previously
    collected data without duplicating rows.
    """
    suffix = ".parquet" if file_format == "parquet" else ".csv"
    path = out_dir / f"{name}{suffix}"
    if not path.exists():
        return pd.DataFrame()
    try:
        if file_format == "parquet":
            return pd.read_parquet(path)
        return pd.read_csv(path, index_col=0)
    except Exception as exc:  # pragma: no cover - filesystem dependent
        logger.warning("Failed to load existing %s from %s: %s", name, path, exc)
        return pd.DataFrame()


def _merge_append(existing: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Append ``new`` rows to ``existing`` and drop exact duplicates.

    Returns the combined DataFrame with the index reset.
    """
    if existing.empty:
        return new.reset_index(drop=True)
    if new.empty:
        return existing.reset_index(drop=True)
    combined = pd.concat([existing, new], ignore_index=True)
    combined = combined.drop_duplicates()
    return combined.reset_index(drop=True)


def get_nse_client() -> Optional[Nse]:
    """Return an ``Nse`` client, or ``None`` if ``nsepython`` is unavailable."""
    if Nse is None:
        logger.error(
            "nsepython is not installed; NSE data collection unavailable"
        )
        return None
    try:
        client = Nse()
        logger.info("NSE client initialised")
        return client
    except Exception as exc:  # pragma: no cover - network dependent
        logger.error("Failed to initialise NSE client: %s", exc)
        return None


def fetch_equity_info(client: Nse, symbol: str) -> dict:
    """Fetch basic equity information for a single NSE symbol.

    Args:
        client: Initialised :class:`nsepython.Nse` client.
        symbol: NSE trading symbol without the ``.NS`` suffix (e.g. ``TITAN``).

    Returns:
        A dict of equity fields (last price, market cap, etc.). Empty dict on
        failure or missing data.
    """
    raw = _retry(client.get_quote, symbol)
    if raw is None or not isinstance(raw, dict):
        logger.warning("No equity info for %s", symbol)
        return {}
    info: dict = {}
    for key in (
        "symbol",
        "companyName",
        "lastPrice",
        "pChange",
        "marketCap",
        "totalTradedVolume",
        "totalTradedValue",
        "dayHigh",
        "dayLow",
        "open",
        "close",
    ):
        if key in raw:
            info[key] = raw[key]
    info["fetched_at"] = pd.Timestamp.now("UTC").isoformat()
    logger.debug("Fetched equity info for %s", symbol)
    return info


def fetch_fii_dii(client: Nse) -> pd.DataFrame:
    """Fetch FII/DII trading activity from NSE.

    Args:
        client: Initialised :class:`nsepython.Nse` client.

    Returns:
        DataFrame with FII/DII net buy/sell values. Empty DataFrame on
        failure or missing data.
    """
    raw = _retry(client.get_fii_dii_data)
    df = _to_dataframe(
        raw,
        default_columns=["category", "buy_value", "sell_value", "net_value"],
    )
    if not df.empty:
        df["fetched_at"] = pd.Timestamp.now("UTC")
    return df


def fetch_bulk_deals(client: Nse) -> pd.DataFrame:
    """Fetch bulk deal data from NSE (market-attention proxy).

    Args:
        client: Initialised :class:`nsepython.Nse` client.

    Returns:
        DataFrame of bulk deals. Empty DataFrame on failure or missing data.
    """
    raw = _retry(client.get_bulk_deal_data)
    return _to_dataframe(raw)


def fetch_block_deals(client: Nse) -> pd.DataFrame:
    """Fetch block deal data from NSE (market-attention proxy).

    Args:
        client: Initialised :class:`nsepython.Nse` client.

    Returns:
        DataFrame of block deals. Empty DataFrame on failure or missing data.
    """
    raw = _retry(client.get_block_deal_data)
    return _to_dataframe(raw)


def fetch_delivery_data(client: Nse, symbol: str) -> pd.DataFrame:
    """Fetch delivery quantity data for a symbol (market-attention proxy).

    Args:
        client: Initialised :class:`nsepython.Nse` client.
        symbol: NSE trading symbol without the ``.NS`` suffix.

    Returns:
        DataFrame of delivery quantity rows. Empty DataFrame on failure or
        missing data.
    """
    raw = _retry(client.get_delivery_data, symbol)
    return _to_dataframe(raw)


def collect_nse_data(
    *,
    universe: Optional[list[str]] = None,
    output_dir: Path | str = "data/raw/nse",
    file_format: str = "parquet",
    include_equity_info: bool = True,
    include_fii_dii: bool = True,
    include_deals: bool = True,
    include_delivery: bool = True,
    incremental: bool = False,
) -> dict[str, object]:
    """Run the NSE data collection pipeline.

    Fetches equity info, FII/DII activity, bulk/block deals, and delivery
    data from NSE India. Each artefact is persisted to ``output_dir`` so the
    pipeline can operate in file regime on subsequent runs.

    When ``incremental=True``, existing artefacts are loaded and new
    observations are appended (de-duplicated) instead of being overwritten.
    Delivery data is merged per symbol; equity info, FII/DII and deal snapshots
    are refreshed in place.

    Args:
        universe: NSE symbols without the ``.NS`` suffix (e.g. ``["TITAN"]``).
            Defaults to the yfinance universe symbols with the suffix stripped.
        output_dir: Directory for raw NSE output files.
        file_format: ``"parquet"`` or ``"csv"``.
        include_equity_info: Whether to fetch per-symbol equity quotes.
        include_fii_dii: Whether to fetch FII/DII activity.
        include_deals: Whether to fetch bulk and block deals.
        include_delivery: Whether to fetch per-symbol delivery data.
        incremental: Whether to append to existing artefacts instead of
            overwriting them.

    Returns:
        A summary dict with keys ``files``, ``equity_info``, ``fii_dii``,
        ``bulk_deals``, ``block_deals``, ``delivery`` and ``errors``.
    """
    client = get_nse_client()
    if client is None:
        return {
            "files": {},
            "equity_info": {},
            "fii_dii": pd.DataFrame(),
            "bulk_deals": pd.DataFrame(),
            "block_deals": pd.DataFrame(),
            "delivery": {},
            "errors": ["nsepython client unavailable"],
        }

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tickers = universe or [
        t.replace(".NS", "") for t in __import__("src.data.collect", fromlist=["UNIVERSE"]).UNIVERSE
    ]

    files: dict[str, Path] = {}
    errors: list[str] = []
    equity_info: dict[str, dict] = {}
    delivery: dict[str, pd.DataFrame] = {}

    # ------------------------------------------------------------------
    # Per-symbol collections (equity info + delivery).
    # ------------------------------------------------------------------
    for symbol in tickers:
        _sleep()
        if include_equity_info:
            info = fetch_equity_info(client, symbol)
            if info:
                equity_info[symbol] = info
            else:
                errors.append(f"no equity info for {symbol}")
        if include_delivery:
            df = fetch_delivery_data(client, symbol)
            if not df.empty:
                if incremental:
                    existing = _load_existing_df(
                        out_dir, f"{symbol}_delivery", file_format=file_format
                    )
                    df = _merge_append(existing, df)
                delivery[symbol] = df
                path = out_dir / f"{symbol}_delivery.{file_format}"
                if file_format == "parquet":
                    df.to_parquet(path)
                else:
                    df.to_csv(path)
                files[f"{symbol}_delivery"] = path
            else:
                errors.append(f"no delivery data for {symbol}")

    # Persist equity info as a single JSON/parquet artefact.
    if include_equity_info and equity_info:
        equity_df = pd.DataFrame.from_dict(equity_info, orient="index")
        equity_df.index.name = "symbol"
        path = out_dir / f"equity_info.{file_format}"
        if file_format == "parquet":
            equity_df.to_parquet(path)
        else:
            equity_df.to_csv(path)
        files["equity_info"] = path

    # ------------------------------------------------------------------
    # Universe-level collections (FII/DII, deals).
    # ------------------------------------------------------------------
    fii_dii = pd.DataFrame()
    bulk_deals = pd.DataFrame()
    block_deals = pd.DataFrame()

    _sleep()
    if include_fii_dii:
        fii_dii = fetch_fii_dii(client)
        if not fii_dii.empty:
            path = out_dir / f"fii_dii.{file_format}"
            if file_format == "parquet":
                fii_dii.to_parquet(path)
            else:
                fii_dii.to_csv(path)
            files["fii_dii"] = path
        else:
            errors.append("no FII/DII data")

    if include_deals:
        _sleep()
        bulk_deals = fetch_bulk_deals(client)
        if not bulk_deals.empty:
            path = out_dir / f"bulk_deals.{file_format}"
            if file_format == "parquet":
                bulk_deals.to_parquet(path)
            else:
                bulk_deals.to_csv(path)
            files["bulk_deals"] = path
        else:
            errors.append("no bulk deals data")

        _sleep()
        block_deals = fetch_block_deals(client)
        if not block_deals.empty:
            path = out_dir / f"block_deals.{file_format}"
            if file_format == "parquet":
                block_deals.to_parquet(path)
            else:
                block_deals.to_csv(path)
            files["block_deals"] = path
        else:
            errors.append("no block deals data")

    logger.info(
        "NSE collection complete: %d files written, %d errors",
        len(files),
        len(errors),
    )
    return {
        "files": files,
        "equity_info": equity_info,
        "fii_dii": fii_dii,
        "bulk_deals": bulk_deals,
        "block_deals": block_deals,
        "delivery": delivery,
        "errors": errors,
    }


def main() -> None:
    """CLI entry point for NSE data collection."""
    import argparse

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    parser = argparse.ArgumentParser(description="Collect NSE India market data")
    parser.add_argument(
        "--incremental",
        action="store_true",
        help="Append new observations to existing artefacts instead of overwriting",
    )
    args = parser.parse_args()
    collect_nse_data(incremental=args.incremental)


if __name__ == "__main__":
    main()
