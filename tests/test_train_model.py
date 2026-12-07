"""Small tests for sequential XGBoost training and evaluation."""

from unittest.mock import Mock

import joblib
import numpy as np
import pandas as pd
import pytest

from src.preprocess_data import add_chronological_splits
from src.train_model import (
    FEATURE_COLUMNS,
    RESULT_COLUMNS,
    evaluate_model,
    get_features,
    get_model_path,
    get_pipeline_run_id,
    train_all_skus,
    train_sku_model,
    validate_splits,
)


@pytest.fixture
def small_data():
    rows = []
    for sku_number in range(1, 3):
        for day_number in range(40):
            row = {
                "date": pd.Timestamp("2025-01-01") + pd.Timedelta(days=day_number),
                "sku_id": f"SKU_{sku_number:03d}",
                "sales": 10 + sku_number * 5 + day_number % 7,
                "price": 10 + sku_number,
                "promotion": day_number % 2,
                "day_of_week": day_number % 7,
                "month": 1 + day_number // 31,
                "day_of_month": day_number % 31 + 1,
                "lag_1": 10 + day_number % 7,
                "lag_7": 12 + day_number % 7,
                "lag_14": 11 + day_number % 7,
                "rolling_mean_7": 13.0 + day_number % 7,
                "rolling_mean_14": 14.0 + day_number % 7,
            }
            rows.append(row)

    return add_chronological_splits(pd.DataFrame(rows))


def test_training_returns_fitted_model_and_predictions(small_data):
    sku_data = small_data[small_data["sku_id"] == "SKU_001"]
    train_data = sku_data[sku_data["split"] == "train"]
    validation_data = sku_data[sku_data["split"] == "validation"]
    model = train_sku_model(train_data, validation_data)

    predictions = model.predict(get_features(validation_data))

    assert len(predictions) == len(validation_data)
    assert model.get_booster().feature_names == FEATURE_COLUMNS


def test_evaluation_metrics_are_calculated_correctly():
    model = Mock()
    model.predict.return_value = np.array([11, 18, 27])
    test_data = pd.DataFrame(
        {
            "sales": [10, 20, 30],
            **{column: [1, 2, 3] for column in FEATURE_COLUMNS},
        }
    )

    metrics = evaluate_model(model, test_data)

    assert metrics["mae"] == pytest.approx(2)
    assert metrics["rmse"] == pytest.approx(np.sqrt(14 / 3))
    assert metrics["mape"] == pytest.approx(10)
    assert metrics["wape"] == pytest.approx(10)


def test_zero_actual_sales_are_handled_safely():
    model = Mock()
    model.predict.return_value = np.array([4, 0])
    test_data = pd.DataFrame(
        {
            "sales": [0, 0],
            **{column: [1, 2] for column in FEATURE_COLUMNS},
        }
    )

    metrics = evaluate_model(model, test_data)

    assert np.isnan(metrics["mape"])
    assert np.isnan(metrics["wape"])
    assert metrics["mae"] == 2
    assert metrics["rmse"] == pytest.approx(np.sqrt(8))


def test_expected_features_are_numeric_and_exclude_identifiers_and_target(small_data):
    features = get_features(small_data)

    assert list(features.columns) == FEATURE_COLUMNS
    assert "date" not in features.columns
    assert "sku_id" not in features.columns
    assert "sales" not in features.columns
    assert all(pd.api.types.is_numeric_dtype(features[column]) for column in features)


def test_each_sku_gets_an_independent_saved_model(small_data, tmp_path):
    model_directory = tmp_path / "models"
    results_path = tmp_path / "results" / "sequential_metrics.csv"

    results = train_all_skus(small_data, model_directory, results_path)

    run_id = results["pipeline_run_id"].iloc[0]
    first_model = joblib.load(model_directory / run_id / "SKU_001.joblib")
    second_model = joblib.load(model_directory / run_id / "SKU_002.joblib")
    saved_results = pd.read_csv(results_path.parent / run_id / results_path.name)
    assert first_model is not second_model
    assert len(results) == 2
    assert list(saved_results.columns) == RESULT_COLUMNS
    assert set(saved_results["sku_id"]) == {"SKU_001", "SKU_002"}


def test_chronological_splits_remain_valid(small_data):
    validate_splits(small_data)

    for _, sku_data in small_data.groupby("sku_id"):
        train_dates = sku_data.loc[sku_data["split"] == "train", "date"]
        validation_dates = sku_data.loc[sku_data["split"] == "validation", "date"]
        test_dates = sku_data.loc[sku_data["split"] == "test", "date"]
        assert train_dates.max() < validation_dates.min()
        assert validation_dates.max() < test_dates.min()


def test_non_chronological_splits_are_rejected(small_data):
    invalid_data = small_data.copy()
    first_train_index = invalid_data.index[invalid_data["split"] == "train"][0]
    first_test_index = invalid_data.index[invalid_data["split"] == "test"][0]
    invalid_data.loc[first_train_index, "split"] = "test"
    invalid_data.loc[first_test_index, "split"] = "train"

    with pytest.raises(ValueError, match="chronological and non-overlapping"):
        validate_splits(invalid_data)


@pytest.mark.parametrize("sku_id", [None, np.nan, "", " ", "../escape", "/tmp/escape", "a/b", "a\\b", ".", "..", "sku.csv", 123])
def test_invalid_sku_identifiers_are_rejected(small_data, sku_id):
    data = small_data.copy()
    data["sku_id"] = sku_id
    with pytest.raises(ValueError, match="SKU"):
        validate_splits(data)


@pytest.mark.parametrize("label", ["training", "typo", "", None])
def test_unknown_split_labels_are_rejected(small_data, label):
    data = small_data.copy()
    data.loc[0, "split"] = label
    with pytest.raises(ValueError, match="split labels"):
        validate_splits(data)


def test_duplicate_sku_dates_are_rejected(small_data):
    data = pd.concat([small_data.iloc[[0]], small_data], ignore_index=True)
    with pytest.raises(ValueError, match="Duplicate SKU/date"):
        validate_splits(data)


@pytest.mark.parametrize("date", [pd.NaT, "invalid", "2025-02-30"])
def test_invalid_dates_are_rejected(small_data, date):
    data = small_data.copy()
    data["date"] = data["date"].astype(object)
    data.loc[0, "date"] = date
    with pytest.raises(ValueError, match="Dates must be valid"):
        validate_splits(data)


@pytest.mark.parametrize("sales", [np.nan, np.inf, -np.inf, -1, "invalid", None])
def test_invalid_sales_targets_are_rejected(small_data, sales):
    data = small_data.copy()
    data["sales"] = data["sales"].astype(object)
    data.loc[0, "sales"] = sales
    with pytest.raises(ValueError, match="Sales targets"):
        validate_splits(data)


def test_model_path_rejects_symlink_escape(tmp_path):
    directory = tmp_path / "models"
    directory.mkdir()
    (directory / "SKU_001.joblib").symlink_to(tmp_path / "outside.joblib")
    with pytest.raises(ValueError, match="output path"):
        get_model_path(directory, "SKU_001")
    assert not (tmp_path / "outside.joblib").exists()


def test_sequential_runs_preserve_models_and_metrics(small_data, tmp_path):
    models = tmp_path / "models"
    metrics = tmp_path / "results" / "metrics.csv"
    first = train_all_skus(small_data, models, metrics)
    first_id = first["pipeline_run_id"].iloc[0]
    model_bytes = (models / first_id / "SKU_001.joblib").read_bytes()
    metrics_bytes = (metrics.parent / first_id / metrics.name).read_bytes()
    second = train_all_skus(small_data, models, metrics)
    second_id = second["pipeline_run_id"].iloc[0]
    assert first_id != second_id
    assert (models / second_id / "SKU_001.joblib").is_file()
    assert (metrics.parent / second_id / metrics.name).is_file()
    assert (models / first_id / "SKU_001.joblib").read_bytes() == model_bytes
    assert (metrics.parent / first_id / metrics.name).read_bytes() == metrics_bytes
    with pytest.raises(FileExistsError):
        train_all_skus(small_data, models, metrics, run_id=first_id)


def test_run_id_environment_and_validation(monkeypatch):
    monkeypatch.setenv("MLOPS_RUN_ID", "pipeline_123")
    assert get_pipeline_run_id() == "pipeline_123"
    assert get_pipeline_run_id("explicit") == "explicit"
    for value in ("../escape", "", "/tmp/run", "a/b"):
        with pytest.raises(ValueError, match="pipeline run ID"):
            get_pipeline_run_id(value)


def test_mixed_zero_sales_percentage_metrics():
    model = Mock()
    model.predict.return_value = np.array([4, 8])
    data = pd.DataFrame({"sales": [0, 10], **{column: [1, 2] for column in FEATURE_COLUMNS}})
    metrics = evaluate_model(model, data)
    assert metrics["mape"] == pytest.approx(20)
    assert metrics["wape"] == pytest.approx(60)


def test_sequential_azure_uploads_use_run_prefix(small_data, tmp_path, monkeypatch):
    upload = Mock()
    monkeypatch.setattr("src.azure_blob_storage.upload_file", upload)
    train_all_skus(small_data, tmp_path / "models", tmp_path / "metrics.csv",
                   storage_backend="azure", run_id="test_run")
    assert [call.args[2] for call in upload.call_args_list] == [
        "sequential/test_run/SKU_001.joblib", "sequential/test_run/SKU_002.joblib", "test_run/metrics.csv"
    ]
    assert all(call.kwargs["overwrite"] is False for call in upload.call_args_list)



def test_missing_datetime_is_rejected(small_data):
    data = small_data.copy()
    data.loc[0, "date"] = pd.NaT
    with pytest.raises(ValueError, match="Dates must be valid"):
        validate_splits(data)
