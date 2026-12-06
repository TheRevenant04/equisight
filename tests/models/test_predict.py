"""Tests for the prediction module."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from joblib import dump as joblib_dump
from sklearn.linear_model import LinearRegression

from src.models.predict import (
    generate_predictions,
    infer_feature_columns,
    load_model,
    prepare_prediction_data,
    predict_pipeline,
    rank_companies,
    save_predictions,
)


@pytest.fixture
def fitted_model(tmp_path: Path) -> LinearRegression:
    """A fitted LinearRegression model saved to a Joblib file."""
    model = LinearRegression()
    X = np.array([[1.0, 2.0], [2.0, 1.0], [3.0, 3.0]])
    y = np.array([3.0, 3.0, 6.0])  # y = x1 + x2
    model.fit(X, y)
    path = tmp_path / "model.joblib"
    joblib_dump(model, path)
    return model


@pytest.fixture
def predict_df() -> pd.DataFrame:
    """A DataFrame with features and metadata for prediction."""
    return pd.DataFrame(
        {
            "ticker": ["A", "A", "B", "B", "C"],
            "date": pd.to_datetime(
                ["2020-01-01", "2020-01-02", "2020-01-01", "2020-01-02", "2020-01-01"]
            ),
            "feat_1": [1.0, 2.0, 3.0, 4.0, np.nan],
            "feat_2": [2.0, 1.0, 1.0, 2.0, 5.0],
        }
    )


def test_infer_feature_columns(predict_df: pd.DataFrame) -> None:
    """infer_feature_columns should exclude metadata and target columns."""
    cols = infer_feature_columns(predict_df)
    assert cols == ["feat_1", "feat_2"]


def test_infer_feature_columns_with_target(predict_df: pd.DataFrame) -> None:
    """infer_feature_columns should exclude the target column."""
    df = predict_df.copy()
    df["target_20d"] = [0.1, 0.2, 0.3, 0.4, 0.5]
    cols = infer_feature_columns(df, target_column="target_20d")
    assert "target_20d" not in cols
    assert cols == ["feat_1", "feat_2"]


def test_prepare_prediction_data_drops_nan(predict_df: pd.DataFrame) -> None:
    """prepare_prediction_data should drop rows with NaN features."""
    X, tickers, dates = prepare_prediction_data(predict_df, ["feat_1", "feat_2"])
    assert len(X) == 4  # row C has NaN feat_1, dropped
    assert list(X["feat_1"]) == [1.0, 2.0, 3.0, 4.0]


def test_generate_predictions(fitted_model: LinearRegression) -> None:
    """generate_predictions should return predictions for the input."""
    X = pd.DataFrame({"feat_1": [1.0, 2.0], "feat_2": [2.0, 1.0]})
    preds = generate_predictions(fitted_model, X)
    np.testing.assert_array_almost_equal(preds, [3.0, 3.0])


def test_rank_companies_orders_by_predicted_return() -> None:
    """rank_companies should rank 1 = highest predicted return per date."""
    preds = np.array([0.1, 0.5, 0.3, 0.2])
    tickers = pd.Series(["A", "A", "B", "B"])
    dates = pd.to_datetime(["2020-01-01", "2020-01-01", "2020-01-01", "2020-01-01"])
    ranked = rank_companies(preds, tickers, dates)
    assert list(ranked["rank"]) == [1, 2, 3, 4]
    assert ranked.iloc[0]["ticker"] == "A"  # 0.5 is highest
    assert ranked.iloc[0]["predicted_return"] == 0.5


def test_rank_companies_top_n() -> None:
    """rank_companies with top_n should return only the top N per date."""
    preds = np.array([0.1, 0.5, 0.3, 0.2, 0.9, 0.4])
    tickers = pd.Series(["A", "A", "B", "B", "C", "C"])
    dates = pd.to_datetime(
        ["2020-01-01", "2020-01-01", "2020-01-01", "2020-01-01", "2020-01-02", "2020-01-02"]
    )
    ranked = rank_companies(preds, tickers, dates, top_n=1)
    assert len(ranked) == 2
    assert ranked.iloc[0]["ticker"] == "A"   # 0.5 highest on 2020-01-01
    assert ranked.iloc[1]["ticker"] == "C"   # 0.9 highest on 2020-01-02


def test_save_predictions_writes_file(tmp_path: Path) -> None:
    """save_predictions should write a Parquet file."""
    df = pd.DataFrame(
        {
            "ticker": ["A"],
            "date": pd.to_datetime(["2020-01-01"]),
            "predicted_return": [0.5],
            "rank": [1],
        }
    )
    path = save_predictions(df, tmp_path)
    assert path.suffix == ".parquet"
    loaded = pd.read_parquet(path)
    pd.testing.assert_frame_equal(loaded, df)


def test_save_predictions_csv_format(tmp_path: Path) -> None:
    """save_predictions should support CSV output."""
    df = pd.DataFrame(
        {
            "ticker": ["A"],
            "date": pd.to_datetime(["2020-01-01"]),
            "predicted_return": [0.5],
            "rank": [1],
        }
    )
    path = save_predictions(df, tmp_path, file_format="csv")
    assert path.suffix == ".csv"
    loaded = pd.read_csv(path, parse_dates=["date"])
    pd.testing.assert_frame_equal(loaded, df)


def test_load_model(fitted_model: LinearRegression, tmp_path: Path) -> None:
    """load_model should load a saved model and predict correctly."""
    path = tmp_path / "loaded_model.joblib"
    joblib_dump(fitted_model, path)
    loaded = load_model(path)
    X = pd.DataFrame({"feat_1": [1.0], "feat_2": [2.0]})
    np.testing.assert_array_almost_equal(loaded.predict(X), [3.0])


def test_predict_pipeline_end_to_end(
    fitted_model: LinearRegression, tmp_path: Path, predict_df: pd.DataFrame
) -> None:
    """predict_pipeline should load, predict, rank and save end-to-end."""
    model_path = tmp_path / "model.joblib"
    joblib_dump(fitted_model, model_path)

    output_path = predict_pipeline(
        model_path,
        predict_df,
        output_dir=tmp_path,
        top_n=2,
        file_format="parquet",
    )
    assert output_path.exists()

    loaded = pd.read_parquet(output_path)
    # Row C has NaN feat_1, so it is dropped.
    assert len(loaded) == 4
    assert "rank" in loaded.columns
    assert "predicted_return" in loaded.columns
