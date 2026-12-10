"""Prediction generation for the trained return-prediction model.

Loads a fitted model artefact, generates forward-return predictions for new
feature data, ranks companies by predicted return, and saves predictions with a
timestamp.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd

from src.features.build import TO_PREDICT

logger = logging.getLogger(__name__)

# Columns that are not model features.
# Built from the explicit TO_PREDICT target set plus metadata columns.
NON_FEATURE_COLUMNS: list[str] = [
    "ticker",
    "date",
    *TO_PREDICT,
    "target",
    "is_suspended",
]


def load_model(path: Path | str) -> object:
    """Load a fitted model from a Joblib artefact.

    Args:
        path: Path to the model artefact.

    Returns:
        The loaded fitted estimator.
    """
    model = joblib.load(path)
    logger.info("Loaded model from %s", path)
    return model


def infer_feature_columns(
    df: pd.DataFrame,
    *,
    target_column: str = "target_20d",
    extra_exclude: Optional[list[str]] = None,
) -> list[str]:
    """Infer feature columns from a DataFrame by excluding non-feature columns.

    Args:
        df: DataFrame containing features, target and metadata columns.
        target_column: Name of the target column to exclude.
        extra_exclude: Additional column names to exclude.

    Returns:
        A list of inferred feature column names.
    """
    exclude = set(NON_FEATURE_COLUMNS) | {target_column}
    if extra_exclude:
        exclude |= set(extra_exclude)
    feature_columns = [c for c in df.columns if c not in exclude]
    logger.info("Inferred %d feature columns", len(feature_columns))
    return feature_columns


def prepare_prediction_data(
    df: pd.DataFrame,
    feature_columns: list[str],
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Prepare features and metadata for prediction.

    Drops rows with NaN in any feature column and returns the feature matrix
    along with ticker and date metadata.

    Args:
        df: DataFrame with features and metadata.
        feature_columns: List of feature column names.

    Returns:
        A tuple of (X, tickers, dates).
    """
    missing = [c for c in feature_columns if c not in df.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")

    df = df.copy()
    before = len(df)
    df = df.dropna(subset=feature_columns)
    dropped = before - len(df)
    if dropped:
        logger.warning("Dropped %d rows with NaN features", dropped)

    X = df[feature_columns].copy()
    tickers = df["ticker"].copy() if "ticker" in df.columns else pd.Series(index=df.index)
    dates = df["date"].copy() if "date" in df.columns else pd.Series(index=df.index)
    return X, tickers, dates


def generate_predictions(
    model: object,
    X: pd.DataFrame,
) -> np.ndarray:
    """Generate predictions using the fitted model.

    Args:
        model: Fitted estimator with a ``predict`` method.
        X: Feature matrix.

    Returns:
        Array of predicted forward returns.
    """
    predictions = model.predict(X)
    logger.info("Generated %d predictions", len(predictions))
    return predictions


def rank_companies(
    predictions: np.ndarray,
    tickers: pd.Series,
    dates: pd.Series,
    top_n: Optional[int] = None,
) -> pd.DataFrame:
    """Rank companies by predicted forward return.

    Args:
        predictions: Array of predicted returns aligned with tickers/dates.
        tickers: Ticker series aligned with predictions.
        dates: Date series aligned with predictions.
        top_n: If set, return only the top N companies per date.

    Returns:
        A DataFrame with columns ``ticker``, ``date``, ``predicted_return``
        and ``rank`` (1 = highest predicted return), sorted by date then rank.
    """
    ranked = pd.DataFrame(
        {
            "ticker": tickers.to_numpy(),
            "date": dates.to_numpy(),
            "predicted_return": predictions,
        }
    )
    ranked["rank"] = ranked.groupby("date")["predicted_return"].rank(
        ascending=False, method="min"
    )
    ranked = ranked.sort_values(["date", "rank"])

    if top_n is not None:
        ranked = ranked[ranked["rank"] <= top_n]

    ranked = ranked.reset_index(drop=True)
    return ranked


def save_predictions(
    predictions_df: pd.DataFrame,
    output_dir: Path | str,
    *,
    file_format: str = "parquet",
    timestamp: bool = True,
) -> Path:
    """Persist predictions to disk with an optional timestamp.

    Args:
        predictions_df: DataFrame of predictions (typically from
            :func:`rank_companies`).
        output_dir: Directory to write into.
        file_format: ``"parquet"`` or ``"csv"``.
        timestamp: Whether to append a UTC timestamp to the filename.

    Returns:
        The path to the written file.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") if timestamp else ""
    suffix = f"_{ts}" if ts else ""

    if file_format == "parquet":
        path = out_dir / f"predictions{suffix}.parquet"
        predictions_df.to_parquet(path, index=False)
    elif file_format == "csv":
        path = out_dir / f"predictions{suffix}.csv"
        predictions_df.to_csv(path, index=False)
    else:  # pragma: no cover - defensive
        raise ValueError(f"Unsupported file format: {file_format!r}")

    logger.info("Saved %d predictions to %s", len(predictions_df), path)
    return path


def predict_pipeline(
    model_path: Path | str,
    df: pd.DataFrame,
    *,
    feature_columns: Optional[list[str]] = None,
    target_column: str = "target_20d",
    output_dir: Path | str = "data/predictions",
    top_n: Optional[int] = None,
    file_format: str = "parquet",
) -> Path:
    """End-to-end prediction pipeline: load model, predict, rank, save.

    Args:
        model_path: Path to the fitted model artefact.
        df: DataFrame with features and metadata.
        feature_columns: Optional list of feature columns. If not provided,
            columns are inferred by excluding non-feature columns.
        target_column: Name of the target column (excluded from features).
        output_dir: Directory to write predictions into.
        top_n: If set, keep only the top N companies per date.
        file_format: ``"parquet"`` or ``"csv"``.

    Returns:
        The path to the written predictions file.
    """
    model = load_model(model_path)

    if feature_columns is None:
        feature_columns = infer_feature_columns(df, target_column=target_column)

    X, tickers, dates = prepare_prediction_data(df, feature_columns)
    predictions = generate_predictions(model, X)

    # Align predictions with the rows that survived NaN dropping.
    ranked = rank_companies(predictions, tickers, dates, top_n=top_n)
    return save_predictions(ranked, output_dir, file_format=file_format)


def main() -> None:
    """CLI entry point for prediction generation (placeholder)."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    logger.info("Prediction module ready. Use predict_pipeline() programmatically.")
