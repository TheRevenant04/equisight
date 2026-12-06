"""Tests for the model training module."""

from __future__ import annotations

from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest
from joblib import load as joblib_load

from src.models.train import (
    TRAIN_FRAC,
    VAL_FRAC,
    CANDIDATE_MODELS,
    EvaluationResult,
    HYPERPARAMETER_GRIDS,
    baseline_predictions,
    evaluate,
    prepare_xy,
    save_model,
    select_best_model,
    split_chronological,
    train_candidate_models,
    tune_model,
)


@pytest.fixture
def panel_df() -> pd.DataFrame:
    """A long-format panel DataFrame with ticker, date, features and target."""
    dates = pd.date_range("2020-01-01", periods=60, freq="B")
    tickers = ["TITAN.NS", "KEI.NS", "POLYCAB.NS"]
    rows = []
    rng = np.random.default_rng(0)
    for ticker in tickers:
        for i, date in enumerate(dates):
            rows.append(
                {
                    "ticker": ticker,
                    "date": date,
                    "feat_1": rng.normal(0, 1),
                    "feat_2": rng.normal(0, 1),
                    "ret_20d": rng.normal(0, 0.05),
                    "target_20d": rng.normal(0, 0.05),
                }
            )
    return pd.DataFrame(rows)


def test_evaluate_basic() -> None:
    """evaluate should return sensible metrics for perfect predictions."""
    y_true = pd.Series([0.01, -0.02, 0.03, 0.0])
    y_pred = pd.Series([0.01, -0.02, 0.03, 0.0])
    result = evaluate(y_true, y_pred)
    assert result.mae == 0.0
    assert result.rmse == 0.0
    assert result.directional_accuracy == 1.0
    assert result.n_samples == 4


def test_evaluate_handles_nan() -> None:
    """evaluate should drop NaN pairs."""
    y_true = pd.Series([0.01, np.nan, 0.03])
    y_pred = pd.Series([0.01, 0.5, np.nan])
    result = evaluate(y_true, y_pred)
    assert result.n_samples == 1


def test_split_chronological(panel_df: pd.DataFrame) -> None:
    """split_chronological should split by date without shuffling."""
    train, val, test = split_chronological(
        panel_df, date_column="date", train_frac=0.5, val_frac=0.25
    )
    train_dates = set(train["date"].unique())
    val_dates = set(val["date"].unique())
    test_dates = set(test["date"].unique())

    # All train dates should precede all val dates, which precede all test dates.
    assert max(train_dates) < min(val_dates)
    assert max(val_dates) < min(test_dates)
    assert len(train) + len(val) + len(test) == len(panel_df)


def test_split_chronological_defaults(panel_df: pd.DataFrame) -> None:
    """split_chronological should use default fractions."""
    train, val, test = split_chronological(panel_df, date_column="date")
    all_dates = sorted(panel_df["date"].unique())
    n = len(all_dates)
    expected_train = int(n * TRAIN_FRAC)
    expected_val = int(n * VAL_FRAC)
    assert len(set(train["date"].unique())) == expected_train
    assert len(set(val["date"].unique())) == expected_val


def test_split_chronological_missing_column(panel_df: pd.DataFrame) -> None:
    """split_chronological should raise if date column is missing."""
    with pytest.raises(ValueError, match="Date column"):
        split_chronological(panel_df, date_column="nonexistent")


def test_baseline_predictions_shapes(panel_df: pd.DataFrame) -> None:
    """baseline_predictions should return val and test arrays of right length."""
    y_train = panel_df["target_20d"].iloc[:60]
    y_val = panel_df["target_20d"].iloc[60:90]
    y_test = panel_df["target_20d"].iloc[90:]
    result = baseline_predictions(y_train, y_val, y_test)

    assert set(result.keys()) == {"historical_average", "zero_return", "momentum"}
    for name in result:
        assert len(result[name]["val"]) == len(y_val)
        assert len(result[name]["test"]) == len(y_test)


def test_baseline_zero_is_zero(panel_df: pd.DataFrame) -> None:
    """zero_return baseline should predict exactly zero."""
    y_train = panel_df["target_20d"].iloc[:60]
    y_val = panel_df["target_20d"].iloc[60:90]
    y_test = panel_df["target_20d"].iloc[90:]
    result = baseline_predictions(y_train, y_val, y_test)
    assert np.all(result["zero_return"]["val"] == 0.0)
    assert np.all(result["zero_return"]["test"] == 0.0)


def test_train_candidate_models(panel_df: pd.DataFrame) -> None:
    """train_candidate_models should fit all candidates and return results."""
    X = panel_df[["feat_1", "feat_2"]].iloc[:60]
    y = panel_df["target_20d"].iloc[:60]
    X_val = panel_df[["feat_1", "feat_2"]].iloc[60:90]
    y_val = panel_df["target_20d"].iloc[60:90]

    fitted, results = train_candidate_models(X, y, X_val, y_val)
    assert set(fitted.keys()) == set(CANDIDATE_MODELS.keys())
    assert set(results.keys()) == set(CANDIDATE_MODELS.keys())
    for name, res in results.items():
        assert isinstance(res, EvaluationResult)
        assert res.n_samples == len(y_val)


def test_select_best_model_rank_correlation() -> None:
    """select_best_model should pick the highest rank correlation by default."""
    results = {
        "a": EvaluationResult(0.1, 0.2, 0.5, 0.8, 10),
        "b": EvaluationResult(0.1, 0.2, 0.5, 0.9, 10),
        "c": EvaluationResult(0.1, 0.2, 0.5, 0.7, 10),
    }
    assert select_best_model(results, metric="rank_correlation") == "b"


def test_select_best_model_rmse() -> None:
    """select_best_model with rmse should pick the lowest RMSE."""
    results = {
        "a": EvaluationResult(0.1, 0.5, 0.5, 0.5, 10),
        "b": EvaluationResult(0.1, 0.2, 0.5, 0.5, 10),
    }
    assert select_best_model(results, metric="rmse") == "b"


def test_prepare_xy_drops_nan() -> None:
    """prepare_xy should drop rows with NaN features or target."""
    df = pd.DataFrame(
        {
            "ticker": ["A", "A", "B"],
            "date": pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-01"]),
            "f1": [1.0, np.nan, 3.0],
            "f2": [4.0, 5.0, 6.0],
            "target": [0.1, 0.2, np.nan],
        }
    )
    X, y, dates = prepare_xy(df, ["f1", "f2"], "target", "date")
    assert len(X) == 1
    assert X.iloc[0, 0] == 1.0


def test_save_model_roundtrip(tmp_path: Path) -> None:
    """save_model should persist a model that can be loaded back."""
    from sklearn.linear_model import LinearRegression

    model = LinearRegression()
    X = np.array([[1.0], [2.0], [3.0]])
    y = np.array([2.0, 4.0, 6.0])
    model.fit(X, y)

    path = save_model(model, tmp_path, "test_model")
    assert path.exists()
    loaded = joblib_load(path)
    np.testing.assert_array_equal(loaded.predict(X), model.predict(X))


def test_candidate_models_defined() -> None:
    """CANDIDATE_MODELS should contain the three expected candidates."""
    assert set(CANDIDATE_MODELS.keys()) == {
        "linear_regression",
        "ridge_regression",
        "random_forest",
    }


def test_hyperparameter_grids_defined() -> None:
    """HYPERPARAMETER_GRIDS should define grids for tunable models."""
    assert "ridge_regression" in HYPERPARAMETER_GRIDS
    assert "random_forest" in HYPERPARAMETER_GRIDS
    assert "alpha" in HYPERPARAMETER_GRIDS["ridge_regression"]
    assert "n_estimators" in HYPERPARAMETER_GRIDS["random_forest"]


def test_tune_model_ridge(panel_df: pd.DataFrame) -> None:
    """tune_model should tune Ridge alpha and return a fitted estimator."""
    X = panel_df[["feat_1", "feat_2"]].iloc[:60]
    y = panel_df["target_20d"].iloc[:60]
    from sklearn.linear_model import Ridge

    estimator = Ridge(random_state=42)
    best_est, best_params = tune_model(
        "ridge_regression", estimator, X, y, cv=2
    )
    assert best_est is not None
    assert "alpha" in best_params
    assert best_params["alpha"] in HYPERPARAMETER_GRIDS["ridge_regression"]["alpha"]


def test_tune_model_no_grid_skips(panel_df: pd.DataFrame) -> None:
    """tune_model should return the estimator unchanged when no grid exists."""
    X = panel_df[["feat_1", "feat_2"]].iloc[:60]
    y = panel_df["target_20d"].iloc[:60]
    from sklearn.linear_model import LinearRegression

    estimator = LinearRegression()
    best_est, best_params = tune_model(
        "linear_regression", estimator, X, y, cv=2
    )
    assert best_params == {}
    assert best_est is estimator


def test_train_candidate_models_with_tune(panel_df: pd.DataFrame) -> None:
    """train_candidate_models should tune when tune=True."""
    X = panel_df[["feat_1", "feat_2"]].iloc[:60]
    y = panel_df["target_20d"].iloc[:60]
    X_val = panel_df[["feat_1", "feat_2"]].iloc[60:90]
    y_val = panel_df["target_20d"].iloc[60:90]

    fitted, results = train_candidate_models(X, y, X_val, y_val, tune=True)
    assert set(fitted.keys()) == set(CANDIDATE_MODELS.keys())
    assert set(results.keys()) == set(CANDIDATE_MODELS.keys())
