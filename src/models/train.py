"""Model training and evaluation for return prediction.

Trains baseline and machine-learning models using chronological train /
validation / test splits (no random shuffling of time-series observations),
evaluates with MAE, RMSE, directional accuracy and rank correlation, selects
the best model on validation data, and keeps the test set untouched until the
final evaluation. Model artefacts are persisted with Joblib.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GridSearchCV
from scipy.stats import spearmanr

from src.features.build import TO_PREDICT

try:
    from xgboost import XGBRegressor
except ImportError:  # pragma: no cover - optional dependency
    XGBRegressor = None

logger = logging.getLogger(__name__)

# Default chronological split fractions.
TRAIN_FRAC: float = 0.6
VAL_FRAC: float = 0.2
# Test gets the remaining 0.2.

# Default feature columns excluded from the model feature set.
# Built from the explicit TO_PREDICT target set plus metadata columns.
NON_FEATURE_COLUMNS: list[str] = [
    "ticker",
    "date",
    *TO_PREDICT,
    "target",
    "is_suspended",
]


@dataclass
class EvaluationResult:
    """Container for model evaluation metrics."""

    mae: float
    rmse: float
    directional_accuracy: float
    rank_correlation: float
    n_samples: int


def evaluate(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> EvaluationResult:
    """Compute evaluation metrics for predicted vs realised returns.

    Args:
        y_true: Realised forward returns.
        y_pred: Predicted forward returns.

    Returns:
        An :class:`EvaluationResult` with MAE, RMSE, directional accuracy,
        rank correlation and sample count.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true = y_true[mask]
    y_pred = y_pred[mask]

    if len(y_true) == 0:
        return EvaluationResult(
            mae=float("nan"),
            rmse=float("nan"),
            directional_accuracy=float("nan"),
            rank_correlation=float("nan"),
            n_samples=0,
        )

    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))

    # Directional accuracy: sign of prediction matches sign of realised return.
    directional_accuracy = float(np.mean(np.sign(y_pred) == np.sign(y_true)))

    # Rank correlation (Spearman). Requires at least 2 samples and variation.
    if len(y_true) > 1 and np.std(y_true) > 0 and np.std(y_pred) > 0:
        rank_correlation = float(spearmanr(y_true, y_pred).statistic)
    else:
        rank_correlation = float("nan")

    return EvaluationResult(
        mae=mae,
        rmse=rmse,
        directional_accuracy=directional_accuracy,
        rank_correlation=rank_correlation,
        n_samples=int(len(y_true)),
    )


def split_chronological(
    df: pd.DataFrame,
    *,
    date_column: str = "date",
    train_frac: float = TRAIN_FRAC,
    val_frac: float = VAL_FRAC,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a panel DataFrame chronologically into train / validation / test.

    The split is performed on unique sorted dates so that all observations on
    or before the train cutoff go to train, observations between the train and
    validation cutoffs go to validation, and the rest go to test. No random
    shuffling is applied.

    Args:
        df: Long-format panel DataFrame with a date column.
        date_column: Name of the date column.
        train_frac: Fraction of unique dates allocated to training.
        val_frac: Fraction of unique dates allocated to validation.

    Returns:
        A tuple of (train, validation, test) DataFrames.

    Raises:
        ValueError: If the fractions are invalid or the date column is missing.
    """
    if date_column not in df.columns:
        raise ValueError(f"Date column {date_column!r} not found in DataFrame")
    if not (0 < train_frac < 1) or not (0 < val_frac < 1) or train_frac + val_frac >= 1:
        raise ValueError("Invalid train_frac / val_frac combination")

    dates = np.sort(df[date_column].unique())
    n_dates = len(dates)
    train_end_idx = int(n_dates * train_frac)
    val_end_idx = int(n_dates * (train_frac + val_frac))

    train_dates = dates[:train_end_idx]
    val_dates = dates[train_end_idx:val_end_idx]
    test_dates = dates[val_end_idx:]

    train = df[df[date_column].isin(train_dates)].copy()
    val = df[df[date_column].isin(val_dates)].copy()
    test = df[df[date_column].isin(test_dates)].copy()

    logger.info(
        "Chronological split: train=%d dates (%d rows), val=%d dates (%d rows), "
        "test=%d dates (%d rows)",
        len(train_dates), len(train),
        len(val_dates), len(val),
        len(test_dates), len(test),
    )
    return train, val, test


def _baseline_historical_average(y_train: pd.Series) -> float:
    """Baseline: predict the historical average return of the training set."""
    return float(y_train.mean())


def _baseline_zero() -> float:
    """Baseline: predict zero return."""
    return 0.0


def baseline_predictions(
    y_train: pd.Series,
    y_val: pd.Series,
    y_test: pd.Series,
    momentum_train: Optional[pd.Series] = None,
    momentum_val: Optional[pd.Series] = None,
    momentum_test: Optional[pd.Series] = None,
) -> dict[str, dict[str, np.ndarray]]:
    """Generate baseline predictions for validation and test sets.

    Baselines:
    - historical_average: mean of training target.
    - zero_return: predict 0.
    - momentum: use the trailing return as the prediction for forward return.

    Args:
        y_train: Training target values.
        y_val: Validation target values.
        y_test: Test target values.
        momentum_train: Optional trailing-return feature for train (unused in
            prediction but kept for interface symmetry).
        momentum_val: Trailing return for validation dates.
        momentum_test: Trailing return for test dates.

    Returns:
        A nested dict {baseline_name: {split: predictions}}.
    """
    hist_avg = _baseline_historical_average(y_train)

    val_hist = np.full(len(y_val), hist_avg)
    test_hist = np.full(len(y_test), hist_avg)

    val_zero = np.zeros(len(y_val))
    test_zero = np.zeros(len(y_test))

    val_momentum = (
        momentum_val.to_numpy(dtype=float) if momentum_val is not None else val_zero
    )
    test_momentum = (
        momentum_test.to_numpy(dtype=float) if momentum_test is not None else test_zero
    )

    return {
        "historical_average": {
            "val": val_hist,
            "test": test_hist,
        },
        "zero_return": {
            "val": val_zero,
            "test": test_zero,
        },
        "momentum": {
            "val": val_momentum,
            "test": test_momentum,
        },
    }


CANDIDATE_MODELS: dict[str, object] = {
    "linear_regression": LinearRegression(),
    "ridge_regression": Ridge(alpha=1.0, random_state=42),
    "random_forest": RandomForestRegressor(
        n_estimators=200, max_depth=8, random_state=42, n_jobs=-1
    ),
}

if XGBRegressor is not None:
    CANDIDATE_MODELS["xgboost"] = XGBRegressor(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
    )

# Hyperparameter grids for tuning. Only models with tunable parameters are
# included; LinearRegression has no hyperparameters to tune.
HYPERPARAMETER_GRIDS: dict[str, dict[str, list]] = {
    "ridge_regression": {
        "alpha": [0.01, 0.1, 1.0, 10.0, 100.0],
    },
    "random_forest": {
        "n_estimators": [100, 200, 400],
        "max_depth": [5, 8, 12, None],
        "min_samples_split": [2, 5, 10],
    },
}

if XGBRegressor is not None:
    HYPERPARAMETER_GRIDS["xgboost"] = {
        "n_estimators": [100, 200],
        "max_depth": [4, 6, 8],
        "learning_rate": [0.01, 0.05, 0.1],
        "subsample": [0.8, 1.0],
    }


def train_candidate_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    models: Optional[dict[str, object]] = None,
    *,
    tune: bool = False,
) -> tuple[dict[str, object], dict[str, EvaluationResult]]:
    """Train candidate models and evaluate each on the validation set.

    When ``tune=True``, each model with a defined hyperparameter grid is tuned
    via :func:`tune_model` before evaluation.

    Args:
        X_train: Training features.
        y_train: Training target.
        X_val: Validation features.
        y_val: Validation target.
        models: Optional dict of name -> unfitted estimator. Defaults to
            :data:`CANDIDATE_MODELS`.
        tune: Whether to tune hyperparameters before training.

    Returns:
        A tuple of (fitted_models, validation_results) where fitted_models maps
        name -> fitted estimator and validation_results maps name ->
        :class:`EvaluationResult`.
    """
    models = models or dict(CANDIDATE_MODELS)
    fitted_models: dict[str, object] = {}
    validation_results: dict[str, EvaluationResult] = {}

    for name, estimator in models.items():
        if tune:
            estimator, best_params = tune_model(name, estimator, X_train, y_train)
            logger.info("%s tuned params: %s", name, best_params)

        logger.info("Training %s on %d samples", name, len(X_train))
        fitted = estimator.fit(X_train, y_train)
        y_pred = fitted.predict(X_val)
        result = evaluate(y_val, y_pred)
        fitted_models[name] = fitted
        validation_results[name] = result
        logger.info(
            "%s validation: MAE=%.4f RMSE=%.4f dir_acc=%.4f rank_corr=%.4f",
            name,
            result.mae,
            result.rmse,
            result.directional_accuracy,
            result.rank_correlation,
        )

    return fitted_models, validation_results


def tune_model(
    name: str,
    estimator: object,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    param_grid: Optional[dict[str, list]] = None,
    cv: int = 3,
    scoring: str = "neg_root_mean_squared_error",
) -> tuple[object, dict[str, object]]:
    """Tune hyperparameters for a single model using GridSearchCV.

    Uses the training data only; the validation set is kept untouched for
    model selection. ``cv`` folds are created chronologically (no shuffling)
    by passing a time-series-aware splitter is not available in GridSearchCV
    directly, so we use standard K-fold on the already-chronologically-sorted
    training data.

    Args:
        name: Model name (for logging).
        estimator: Unfitted estimator instance.
        X_train: Training features.
        y_train: Training target.
        param_grid: Optional hyperparameter grid. Defaults to
            :data:`HYPERPARAMETER_GRIDS[name]`.
        cv: Number of cross-validation folds.
        scoring: Scoring metric for grid search.

    Returns:
        A tuple of (best_estimator, best_params).
    """
    grid = param_grid or HYPERPARAMETER_GRIDS.get(name, {})
    if not grid:
        logger.info("No hyperparameter grid for %s; skipping tuning", name)
        return estimator, {}

    logger.info("Tuning hyperparameters for %s with grid %s", name, grid)
    search = GridSearchCV(
        estimator=estimator,
        param_grid=grid,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    logger.info(
        "%s tuning complete: best_score=%.4f best_params=%s",
        name,
        search.best_score_,
        search.best_params_,
    )
    return search.best_estimator_, search.best_params_


def select_best_model(
    validation_results: dict[str, EvaluationResult],
    *,
    metric: str = "rank_correlation",
) -> str:
    """Select the best model name from validation results.

    By default selects the model with the highest rank correlation on the
    validation set. If ``metric`` is ``"rmse"`` or ``"mae"``, selects the
    lowest value.

    Args:
        validation_results: Mapping of model name to validation result.
        metric: Metric to rank by (``"rank_correlation"``, ``"rmse"``,
            ``"mae"``, or ``"directional_accuracy"``).

    Returns:
        The name of the best model.

    Raises:
        ValueError: If an unknown metric is requested.
    """
    if metric in ("rank_correlation", "directional_accuracy"):
        best_name = max(
            validation_results,
            key=lambda n: getattr(validation_results[n], metric),
        )
    elif metric in ("rmse", "mae"):
        best_name = min(
            validation_results,
            key=lambda n: getattr(validation_results[n], metric),
        )
    else:
        raise ValueError(f"Unknown selection metric: {metric!r}")
    logger.info("Selected best model %s by %s", best_name, metric)
    return best_name


def evaluate_on_test(
    model: object,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    baselines: dict[str, np.ndarray],
    baseline_names: Optional[list[str]] = None,
) -> dict[str, EvaluationResult]:
    """Evaluate the selected model and baselines on the untouched test set.

    Args:
        model: Fitted model estimator.
        X_test: Test features.
        y_test: Test target.
        baselines: Mapping of baseline name -> test predictions.
        baseline_names: Optional subset of baseline names to include.

    Returns:
        A mapping of model/baseline name to :class:`EvaluationResult`.
    """
    baseline_names = baseline_names or list(baselines.keys())
    y_pred = model.predict(X_test)
    results: dict[str, EvaluationResult] = {"model": evaluate(y_test, y_pred)}

    for name in baseline_names:
        if name in baselines:
            # baselines[name] is {val: ..., test: ...}; use the test split.
            baseline_preds = baselines[name]
            test_preds = baseline_preds["test"] if isinstance(baseline_preds, dict) else baseline_preds
            results[name] = evaluate(y_test, test_preds)

    return results


def save_model(model: object, output_dir: Path | str, model_name: str) -> Path:
    """Persist a fitted model to disk with Joblib.

    Args:
        model: Fitted estimator.
        output_dir: Directory to write the model artefact into.
        model_name: Name used in the artefact filename.

    Returns:
        The path to the written model file.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{model_name}.joblib"
    joblib.dump(model, path)
    logger.info("Saved model %s to %s", model_name, path)
    return path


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


def prepare_xy(
    df: pd.DataFrame,
    feature_columns: list[str],
    target_column: str,
    date_column: str = "date",
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Split a DataFrame into features (X), target (y), and dates.

    Drops rows with NaN in any feature column or the target column.

    Args:
        df: Long-format panel DataFrame.
        feature_columns: List of feature column names.
        target_column: Name of the target column.
        date_column: Name of the date column.

    Returns:
        A tuple of (X, y, dates).
    """
    required = feature_columns + [target_column, date_column]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df = df[required + ["ticker"] if "ticker" in df.columns else required].copy()
    before = len(df)
    df = df.dropna(subset=feature_columns + [target_column])
    dropped = before - len(df)
    if dropped:
        logger.warning("Dropped %d rows with NaN features/target", dropped)

    X = df[feature_columns].copy()
    y = df[target_column].copy()
    dates = df[date_column].copy()
    return X, y, dates


def train_pipeline(
    df: pd.DataFrame,
    *,
    feature_columns: list[str],
    target_column: str = "target_20d",
    date_column: str = "date",
    train_frac: float = TRAIN_FRAC,
    val_frac: float = VAL_FRAC,
    selection_metric: str = "rank_correlation",
    model_output_dir: Path | str = "models",
    momentum_column: Optional[str] = None,
    tune: bool = False,
) -> dict[str, object]:
    """Run the full training, validation and test-evaluation pipeline.

    Splits the data chronologically, trains candidate models, selects the best
    on validation data, evaluates the selected model and baselines on the
    untouched test set, and persists the selected model artefact.

    Args:
        df: Long-format panel DataFrame with ticker, date, features and target.
        feature_columns: List of feature column names.
        target_column: Name of the forward-return target column.
        date_column: Name of the date column.
        train_frac: Fraction of unique dates for training.
        val_frac: Fraction of unique dates for validation.
        selection_metric: Metric used to select the best model.
        model_output_dir: Directory to persist the selected model artefact.
        momentum_column: Optional column to use as the momentum baseline.
        tune: Whether to tune hyperparameters for candidate models before
            training.

    Returns:
        A summary dict with keys: train/val/test results, best model name,
        baseline results, and the model path.
    """
    train, val, test = split_chronological(
        df, date_column=date_column, train_frac=train_frac, val_frac=val_frac
    )

    X_train, y_train, _ = prepare_xy(train, feature_columns, target_column, date_column)
    X_val, y_val, val_dates = prepare_xy(val, feature_columns, target_column, date_column)
    X_test, y_test, test_dates = prepare_xy(test, feature_columns, target_column, date_column)

    # Baselines.
    momentum_val = (
        val[momentum_column] if momentum_column and momentum_column in val.columns else None
    )
    momentum_test = (
        test[momentum_column] if momentum_column and momentum_column in test.columns else None
    )
    baselines = baseline_predictions(
        y_train,
        y_val,
        y_test,
        momentum_val=momentum_val,
        momentum_test=momentum_test,
    )
    baseline_val_results = {
        name: evaluate(y_val, preds["val"]) for name, preds in baselines.items()
    }
    baseline_test_results = {
        name: evaluate(y_test, preds["test"]) for name, preds in baselines.items()
    }

    # Train candidates and select best on validation.
    fitted_models, val_results = train_candidate_models(
        X_train, y_train, X_val, y_val, tune=tune
    )
    best_name = select_best_model(val_results, metric=selection_metric)
    best_model = fitted_models[best_name]

    # Evaluate selected model and baselines on untouched test set.
    test_results = evaluate_on_test(best_model, X_test, y_test, baselines)

    # Persist the selected model.
    model_path = save_model(best_model, model_output_dir, best_name)

    # Compare ML vs best baseline on test.
    model_rmse = test_results["model"].rmse
    best_baseline_rmse = min(
        (r.rmse for n, r in test_results.items() if n != "model"), default=float("nan")
    )
    ml_improves = bool(model_rmse < best_baseline_rmse)
    logger.info(
        "Test results: model RMSE=%.4f vs best baseline RMSE=%.4f -> ML improves=%s",
        model_rmse,
        best_baseline_rmse,
        ml_improves,
    )

    return {
        "best_model": best_name,
        "best_model_object": best_model,
        "model_path": model_path,
        "validation_results": {n: r for n, r in val_results.items()},
        "baseline_validation_results": baseline_val_results,
        "test_results": {n: r for n, r in test_results.items()},
        "baseline_test_results": baseline_test_results,
        "ml_improves_over_baseline": ml_improves,
    }


def main() -> None:
    """CLI entry point for model training (placeholder)."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    logger.info("Model training module ready. Use train_pipeline() programmatically.")
