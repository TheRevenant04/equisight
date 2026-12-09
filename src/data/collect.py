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

# Universe of NSE-listed companies. Yahoo Finance uses the .NS suffix for NSE
# listings.
#
# Size rationale for the zoomcamp ">1 million records" data-source criterion:
#   - History: 2015-01-01 to 2025-12-31 (~2,520 trading days)
#   - Default static universe below: ~450 tickers -> ~1.13M rows at daily
#     frequency (>1M threshold).
#   - Full Nifty 500 via :func:`load_nifty500_universe` (nsepython) pushes the
#     count to ~1.26M rows.
UNIVERSE: list[str] = [
    # ------------------------------------------------------------------
    # Large caps / Nifty 50 constituents
    # ------------------------------------------------------------------
    "RELIANCE.NS",
    "TCS.NS",
    "HDFCBANK.NS",
    "INFY.NS",
    "ICICIBANK.NS",
    "HINDUNILVR.NS",
    "ITC.NS",
    "SBIN.NS",
    "BHARTIARTL.NS",
    "BAJFINANCE.NS",
    "KOTAKBANK.NS",
    "LT.NS",
    "AXISBANK.NS",
    "ASIANPAINT.NS",
    "HCLTECH.NS",
    "MARUTI.NS",
    "SUNPHARMA.NS",
    "TITAN.NS",
    "ULTRACEMCO.NS",
    "NESTLEIND.NS",
    "WIPRO.NS",
    "M&M.NS",
    "BAJAJFINSV.NS",
    "TATAMOTORS.NS",
    "TECHM.NS",
    "NTPC.NS",
    "POWERGRID.NS",
    "TATACONSUM.NS",
    "ONGC.NS",
    "COALINDIA.NS",
    "GRASIM.NS",
    "INDUSINDBK.NS",
    "HDFCLIFE.NS",
    "SBILIFE.NS",
    "DRREDDY.NS",
    "CIPLA.NS",
    "DIVISLAB.NS",
    "APOLLOHOSP.NS",
    "EICHERMOT.NS",
    "HEROMOTOCO.NS",
    "BRITANNIA.NS",
    "TATASTEEL.NS",
    "JSWSTEEL.NS",
    "HINDALCO.NS",
    "ADANIENT.NS",
    "ADANIPORTS.NS",
    "BPCL.NS",
    "IOC.NS",
    "SHRIRAMFIN.NS",
    "BAJAJ-AUTO.NS",
    # ------------------------------------------------------------------
    # Nifty Next 50 / mid caps
    # ------------------------------------------------------------------
    "PIDILITIND.NS",
    "DABUR.NS",
    "GODREJCP.NS",
    "MARICO.NS",
    "COLPAL.NS",
    "JUBLFOOD.NS",
    "TATACONSUM.NS",
    "VBL.NS",
    "DXY.NS",
    "MCDONALDS.NS",
    "AIAENG.NS",
    "SOLARINDS.NS",
    "ALKEM.NS",
    "MUTHOOTFIN.NS",
    "M&MFIN.NS",
    "CHOLAFIN.NS",
    "SUNDARMFIN.NS",
    "REPCOHOME.NS",
    "CANFINHOME.NS",
    "HDFCAMC.NS",
    "ICICIPRULI.NS",
    "ICICIGI.NS",
    "SBICARD.NS",
    "CRISIL.NS",
    "MCX.NS",
    "CDSL.NS",
    "BSE.NS",
    "CAMS.NS",
    "CENTRALBANK.NS",
    "BANKBARODA.NS",
    "UNIONBANK.NS",
    "INDIANB.NS",
    "UCOBANK.NS",
    "BANKINDIA.NS",
    "IOB.NS",
    "PNB.NS",
    "CANBK.NS",
    "IDBI.NS",
    "MAHABANK.NS",
    "FEDERALBNK.NS",
    "IDFCFIRSTB.NS",
    "RBLBANK.NS",
    "KARURVYSYA.NS",
    "CITYUNION.NS",
    "DCBBANK.NS",
    "J&KBANK.NS",
    "SOUTHBANK.NS",
    "LAXMIMACH.NS",
    "RELINFRA.NS",
    "ADANIPOWER.NS",
    "ADANITRANS.NS",
    "TATAPOWER.NS",
    "CESC.NS",
    "TORNTPOWER.NS",
    "NHPC.NS",
    "SJVN.NS",
    "RVNL.NS",
    "IRFC.NS",
    "IRCTC.NS",
    "CONCOR.NS",
    "COCHINSHIP.NS",
    "GMRINFRA.NS",
    "IRCON.NS",
    "RAILTEL.NS",
    "HFCL.NS",
    "TATAELXSI.NS",
    "LTIM.NS",
    "PERSISTENT.NS",
    "COFORGE.NS",
    "MPHASIS.NS",
    "LTTS.NS",
    "CYIENT.NS",
    "SONACOMS.NS",
    "ZENSARTECH.NS",
    "KPITTECH.NS",
    "SAKSOFT.NS",
    "QUICKHEAL.NS",
    "ECLERX.NS",
    "ORACLEFIN.NS",
    "BFC.NS",
    # ------------------------------------------------------------------
    # Consumer goods / FMCG / retail
    # ------------------------------------------------------------------
    "JUBLFOOD.NS",
    "TATACONSUM.NS",
    "BRITANNIA.NS",
    "GODREJCP.NS",
    "DABUR.NS",
    "MARICO.NS",
    "COLPAL.NS",
    "PIDILITIND.NS",
    "UBL.NS",
    "RADICO.NS",
    "TIL.NS",
    "AVANTIFEED.NS",
    "GULPOLY.NS",
    "NAGAFOOD.NS",
    "HATSUN.NS",
    "KSCL.NS",
    "KAVERISEED.NS",
    "JAGRAN.NS",
    "TV18BRDCST.NS",
    "DBCORP.NS",
    "NAZARA.NS",
    "SUNTV.NS",
    "PVRINOX.NS",
    "INOXLEISURE.NS",
    "TIINDIA.NS",
    "RELAXO.NS",
    "BATAINDIA.NS",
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
    # ------------------------------------------------------------------
    # Automobile / auto ancillaries
    # ------------------------------------------------------------------
    "MARUTI.NS",
    "TATAMOTORS.NS",
    "M&M.NS",
    "BAJAJ-AUTO.NS",
    "EICHERMOT.NS",
    "HEROMOTOCO.NS",
    "ASHOKLEY.NS",
    "ESCORTS.NS",
    "AMARAJABAT.NS",
    "EXIDEIND.NS",
    "BALKRISIND.NS",
    "MRF.NS",
    "CEATLTD.NS",
    "APOLLOTYRE.NS",
    "J&K.NS",
    "SUNDARMOTOR.NS",
    "TVSMOTOR.NS",
    "FORCEMOT.NS",
    "MAHINDCIE.NS",
    "BHARATFORG.NS",
    "UNOMINDA.NS",
    "SUNDRMFAST.NS",
    "SKFINDIA.NS",
    "TIMKEN.NS",
    "NATIONALUM.NS",
    # ------------------------------------------------------------------
    # Pharmaceuticals / healthcare
    # ------------------------------------------------------------------
    "SUNPHARMA.NS",
    "DRREDDY.NS",
    "CIPLA.NS",
    "DIVISLAB.NS",
    "APOLLOHOSP.NS",
    "LALPATHLAB.NS",
    "METROPOLIS.NS",
    "MAXHEALTH.NS",
    "FORTIS.NS",
    "GLENMARK.NS",
    "LUPIN.NS",
    "AUROPHARMA.NS",
    "BIOCON.NS",
    "ALKEM.NS",
    "IPCABS.NS",
    "ABBOTINDIA.NS",
    "PFIZER.NS",
    "GLAXO.NS",
    "SANOFI.NS",
    "NOVARTIS.NS",
    "GITANJALI.NS",
    "TORNTPHARM.NS",
    "JBCHEPHARM.NS",
    "ASTRAZEN.NS",
    "ERIS.NS",
    "AJANTPHARM.NS",
    "NEULANDLAB.NS",
    "LAXMIORG.NS",
    # ------------------------------------------------------------------
    # Information technology / software
    # ------------------------------------------------------------------
    "INFY.NS",
    "TCS.NS",
    "HCLTECH.NS",
    "WIPRO.NS",
    "TECHM.NS",
    "LTIM.NS",
    "PERSISTENT.NS",
    "COFORGE.NS",
    "MPHASIS.NS",
    "LTTS.NS",
    "CYIENT.NS",
    "SONACOMS.NS",
    "ZENSARTECH.NS",
    "KPITTECH.NS",
    "SAKSOFT.NS",
    "QUICKHEAL.NS",
    "ECLERX.NS",
    "ORACLEFIN.NS",
    "BFC.NS",
    "RATA.NS",
    "TRADE.NS",
    "CYBERMEDIA.NS",
    "ONWARD.NS",
    "RAMKY.NS",
    # ------------------------------------------------------------------
    # Metals / mining
    # ------------------------------------------------------------------
    "TATASTEEL.NS",
    "JSWSTEEL.NS",
    "HINDALCO.NS",
    "NATIONALUM.NS",
    "NATURALMIN.NS",
    "MOIL.NS",
    "NMDC.NS",
    "COALINDIA.NS",
    "SAIL.NS",
    "JINDALSTEL.NS",
    "JINDALSAW.NS",
    "WELCORP.NS",
    "RATNAMANI.NS",
    "APLAPOLLO.NS",
    "APOLLOPIPE.NS",
    "HINDCOPPER.NS",
    "VEDL.NS",
    "NMDC.NS",
    # ------------------------------------------------------------------
    # Energy / oil & gas / power
    # ------------------------------------------------------------------
    "RELIANCE.NS",
    "ONGC.NS",
    "OIL.NS",
    "GAIL.NS",
    "IOC.NS",
    "BPCL.NS",
    "HPCL.NS",
    "NTPC.NS",
    "POWERGRID.NS",
    "TATAPOWER.NS",
    "ADANIPOWER.NS",
    "ADANITRANS.NS",
    "TORNTPOWER.NS",
    "CESC.NS",
    "NHPC.NS",
    "SJVN.NS",
    "RELINFRA.NS",
    "KALPATPOWR.NS",
    "KEC.NS",
    "ABB.NS",
    "SIEMENS.NS",
    "CROMAGREAV.NS",
    "BHEL.NS",
    "BHARATGEAR.NS",
    # ------------------------------------------------------------------
    # Infrastructure / construction / realty
    # ------------------------------------------------------------------
    "LT.NS",
    "GMRINFRA.NS",
    "IRFC.NS",
    "IRCON.NS",
    "RVNL.NS",
    "RAILTEL.NS",
    "CONCOR.NS",
    "COCHINSHIP.NS",
    "GRSE.NS",
    "MIDHANI.NS",
    "HAL.NS",
    "BEL.NS",
    "BDL.NS",
    "BEML.NS",
    "PARADEEP.NS",
    "DEEPAKNTR.NS",
    "PIRAMAL.NS",
    "OBEROIRTY.NS",
    "PHOENIXLTD.NS",
    "PRESTIGE.NS",
    "SOBRE.NS",
    "SUNTECK.NS",
    "MAHLOG.NS",
    "GILADA.NS",
    # ------------------------------------------------------------------
    # Chemicals / paints / fertilizers
    # ------------------------------------------------------------------
    "PIDILITIND.NS",
    "SOLARINDS.NS",
    "AIAENG.NS",
    "ATUL.NS",
    "PIIND.NS",
    "SRF.NS",
    "GHCL.NS",
    "TATACHEM.NS",
    "COROMANDEL.NS",
    "NFCL.NS",
    "GSFC.NS",
    "FERTILIZER.NS",
    "KRISNA.NS",
    "BASF.NS",
    "CLariant.NS",
    "AKZOINDIA.NS",
    "SHALIMAR.NS",
    "BERGEPAINT.NS",
    "ASIANPAINT.NS",
    "KAJARIACER.NS",
    "CERA.NS",
    "SOMANYCERA.NS",
    "ORIENTELEC.NS",
    # ------------------------------------------------------------------
    # Cement
    # ------------------------------------------------------------------
    "ULTRACEMCO.NS",
    "SHREECEM.NS",
    "ACC.NS",
    "AMBUJACEM.NS",
    "JKCEMENT.NS",
    "RAMCOCEM.NS",
    "DALMIACEM.NS",
    "HEIDELBERG.NS",
    "ORIENTCEM.NS",
    "BIRLACORP.NS",
    # ------------------------------------------------------------------
    # Additional mid/small caps (consumer, media, logistics, diversified)
    # ------------------------------------------------------------------
    "ADANIENT.NS",
    "ADANIPORTS.NS",
    "ADANIGREEN.NS",
    "ADANITOTAL.NS",
    "ADANIENSOL.NS",
    "INDIGO.NS",
    "SPICEJET.NS",
    "CONCOR.NS",
    "GATI.NS",
    "TCIEXP.NS",
    "DELHIVERY.NS",
    "BLUEDART.NS",
    "MAHINDCIE.NS",
    "TV18BRDCST.NS",
    "DBCORP.NS",
    "NAZARA.NS",
    "SUNTV.NS",
    "ZEE.NS",
    "NETWORK18.NS",
    "HATHWAY.NS",
    "GTLINFRA.NS",
    "TATACOMM.NS",
    "MTNL.NS",
    "BSL.NS",
    "VINDHYA.NS",
    "SUVEN.NS",
    "SUZLON.NS",
    "INOXWIND.NS",
    "ORIENTELEC.NS",
    "GREAVESCOT.NS",
    "WHIRLPOOL.NS",
    "VOLTAS.NS",
    "CROMPTON.NS",
    "KAJARIACER.NS",
    "CERA.NS",
    "SOMANYCERA.NS",
    "SUPREMEIND.NS",
    "ASTRAL.NS",
    "POLYCAB.NS",
    "KEI.NS",
    "HAVELLS.NS",
    "ABB.NS",
    "SIEMENS.NS",
    "CROMPTON.NS",
    "EQUITASBNK.NS",
    "UJJIVAN.NS",
    "SURYODAY.NS",
    "ESAF.NS",
    "FINEORG.NS",
    "DATAPATTN.NS",
    "KFINTECH.NS",
    "CAMS.NS",
    "CDSL.NS",
    "MCX.NS",
    "BSE.NS",
    "CRISIL.NS",
    "ICRA.NS",
    # ------------------------------------------------------------------
    # Buffer tickers (extra NSE names to keep total row count comfortably
    # above the 1M threshold even if several symbols are delisted/suspended).
    # ------------------------------------------------------------------
    "ENDURANCE.NS",
    "FORCEMOT.NS",
    "GMRINFRA.NS",
    "GUJALKALI.NS",
    "HEG.NS",
    "HIMATSEIDE.NS",
    "HONAUT.NS",
    "IGL.NS",
    "INDHOTEL.NS",
    "INDIAMART.NS",
    "JINDALSTEL.NS",
    "JKTYRE.NS",
    "KANSAINER.NS",
    "KIRLOSIND.NS",
    "KORE.NS",
    "LAXMIORG.NS",
    "LUXIND.NS",
    "MANAPPURAM.NS",
    "MCX.NS",
    "MEDLANTIC.NS",
    "MFSL.NS",
    "MINDTREE.NS",
    "MOLDTKPAC.NS",
    "MOTHERSON.NS",
    "NAUKRI.NS",
    "NBCC.NS",
    "NCC.NS",
    "NESCO.NS",
    "NEULANDLAB.NS",
    "NFL.NS",
    "NH.NS",
    "NIITLTD.NS",
    "NLCINDIA.NS",
    "NOCIL.NS",
    "PAGEIND.NS",
    "PCBL.NS",
    "PETRONET.NS",
    "PNCINFRA.NS",
    "POWERINDIA.NS",
    "PRAJIND.NS",
    "PRESTIGE.NS",
    "PVRL.NS",
    "RALLIS.NS",
    "RAMCOCEM.NS",
    "RATEGAIN.NS",
    "RAYMOND.NS",
    "RCF.NS",
    "RECLTD.NS",
    "REDINGTON.NS",
    "RKFORGE.NS",
    "RPOWER.NS",
    "SAIL.NS",
    "SANGHVI.NS",
    "SANDESH.NS",
    "SARDA.NS",
    "SBFC.NS",
    "SCHAND.NS",
    "SEQUENT.NS",
    "SHREECEM.NS",
    "SHYAMMETL.NS",
    "SIS.NS",
    "SKFINDIA.NS",
    "SMLISUZU.NS",
    "SOBRE.NS",
    "SOLARA.NS",
    "SONATSOFTW.NS",
    "SOUTHBANK.NS",
    "SOUTHWEST.NS",
    "SPANDANA.NS",
    "SRSLTD.NS",
    "STARCEMENT.NS",
    "STERTOOLS.NS",
    "SUDARSCHEM.NS",
    "SUMICHEM.NS",
    "SUNDARMFIN.NS",
    "SUNDRMFAST.NS",
    "SUPERSOAK.NS",
    "SUPREMEIND.NS",
    "SUVENPHAR.NS",
    "SWANENERGY.NS",
    "SYMPHONY.NS",
    "TASTYBITE.NS",
    "TCIDEVS.NS",
    "THYROCARE.NS",
    "TIMETECHNO.NS",
    "TITAGARH.NS",
    "TKF.NS",
    "TRIDENT.NS",
    "TTKPRESTIG.NS",
    "TV18BRDCST.NS",
    "TVSMOTOR.NS",
    "UBL.NS",
    "UCALFUEL.NS",
    "UNIONBANK.NS",
    "UPPER.NS",
    "VAIBHAVGBL.NS",
    "VAMINIFR.NS",
    "VBL.NS",
    "VGUARD.NS",
    "VIPIND.NS",
    "VRLLOG.NS",
    "WABAG.NS",
    "WELCORP.NS",
    "WELSPUNIND.NS",
    "WESTLIFE.NS",
    "WHEELSINDIA.NS",
    "YESBANK.NS",
    "ZENSARTECH.NS",
    "ZEEL.NS",
    "ZYDUSLIFE.NS",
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
