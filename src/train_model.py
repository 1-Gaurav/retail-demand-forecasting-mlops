"""Train and evaluate one XGBoost model per SKU, one at a time."""

from pathlib import Path
import os
import re
from uuid import uuid4
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

if __package__:
    from .mlflow_tracking import get_model_comparison_tags, log_training_result, setup_mlflow
else:
    from mlflow_tracking import get_model_comparison_tags, log_training_result, setup_mlflow


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed_sales.csv"
MODEL_DIRECTORY = PROJECT_ROOT / "models"
RESULTS_PATH = PROJECT_ROOT / "results" / "sequential_metrics.csv"
FEATURE_COLUMNS = [
    "price",
    "promotion",
    "day_of_week",
    "month",
    "day_of_month",
    "lag_1",
    "lag_7",
    "lag_14",
    "rolling_mean_7",
    "rolling_mean_14",
]
RESULT_COLUMNS = [
    "sku_id",
    "pipeline_run_id",
    "validation_mae",
    "validation_rmse",
    "test_mae",
    "test_rmse",
    "test_mape",
    "test_wape",
    "training_seconds",
]


def validate_identifier(value, name):
    """Allow short filename components made of letters, numbers, underscores and hyphens."""
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", value):
        raise ValueError(f"Invalid {name}: use 1-128 letters, numbers, underscores or hyphens")
    return value


def get_pipeline_run_id(run_id=None):
    """Use a supplied run ID or generate a unique ID for this execution."""
    if run_id is None:
        run_id = os.environ.get("MLOPS_RUN_ID")
    if run_id is None:
        run_id = uuid4().hex
    return validate_identifier(run_id, "pipeline run ID")


def prepare_output_paths(model_directory, results_path, run_id):
    """Reserve a fresh model directory and keep metrics under the same run ID."""
    model_directory = Path(model_directory) / run_id
    results_path = Path(results_path)
    results_path = results_path.parent / run_id / results_path.name
    model_directory.mkdir(parents=True, exist_ok=False)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    if results_path.exists():
        raise FileExistsError(f"Run metrics already exist: {results_path}")
    return model_directory, results_path


def get_model_path(model_directory, sku_id):
    """Build a safe model path, including protection against existing symlinks."""
    validate_identifier(sku_id, "SKU identifier")
    model_directory = Path(model_directory).resolve()
    model_path = model_directory / f"{sku_id}.joblib"
    if model_path.resolve().parent != model_directory or model_path.is_symlink():
        raise ValueError("Model output path must stay inside the model directory")
    return model_path


def get_features(data):
    """Return numeric model inputs, excluding date, SKU, and target columns."""
    missing_columns = [column for column in FEATURE_COLUMNS if column not in data.columns]
    if missing_columns:
        raise ValueError(f"Missing model feature columns: {missing_columns}")

    features = data[FEATURE_COLUMNS].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(features.to_numpy()).all():
        raise ValueError("Model features must contain only finite numeric values")
    return features


def train_sku_model(train_data, validation_data):
    """Fit one small XGBoost regressor using a SKU's training rows."""
    if train_data.empty or validation_data.empty:
        raise ValueError("Training and validation data must both contain rows")

    train_features = get_features(train_data)
    validation_features = get_features(validation_data)
    train_sales = pd.to_numeric(train_data["sales"], errors="raise")
    validation_sales = pd.to_numeric(validation_data["sales"], errors="raise")

    model = XGBRegressor(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.1,
        random_state=42,
        n_jobs=1,
        objective="reg:squarederror",
        verbosity=0,
    )
    model.fit(
        train_features,
        train_sales,
        eval_set=[(validation_features, validation_sales)],
        verbose=False,
    )
    return model


def evaluate_model(model, test_data):
    """Calculate error metrics, treating percentage metrics safely at zero."""
    if test_data.empty:
        raise ValueError("Evaluation data must contain rows")

    actual_sales = pd.to_numeric(test_data["sales"], errors="raise").to_numpy()
    predicted_sales = model.predict(get_features(test_data))
    absolute_errors = np.abs(actual_sales - predicted_sales)

    nonzero_sales = actual_sales != 0
    if nonzero_sales.any():
        mape = np.mean(absolute_errors[nonzero_sales] / np.abs(actual_sales[nonzero_sales])) * 100
    else:
        mape = float("nan")

    total_actual_sales = np.abs(actual_sales).sum()
    if total_actual_sales > 0:
        wape = absolute_errors.sum() / total_actual_sales * 100
    else:
        wape = float("nan")

    return {
        "mae": mean_absolute_error(actual_sales, predicted_sales),
        "rmse": np.sqrt(mean_squared_error(actual_sales, predicted_sales)),
        "mape": mape,
        "wape": wape,
    }


def validate_splits(data):
    """Check that Phase 3 split labels are present and chronological."""
    required_columns = ["sku_id", "date", "sales", "split", *FEATURE_COLUMNS]
    missing_columns = [column for column in required_columns if column not in data.columns]
    if missing_columns:
        raise ValueError(f"Missing required training columns: {missing_columns}")
    if data.empty:
        raise ValueError("Processed training data must not be empty")

    if data["sku_id"].isna().any():
        raise ValueError("SKU identifiers must not be missing")
    for sku_id in data["sku_id"].unique():
        validate_identifier(sku_id, "SKU identifier")
    if not data["split"].isin(["train", "validation", "test"]).all():
        raise ValueError("Unknown or missing split labels")
    if not pd.api.types.is_datetime64_any_dtype(data["date"]) or data["date"].isna().any():
        raise ValueError("Dates must be valid datetime values without missing dates")
    if data.duplicated(["sku_id", "date"]).any():
        raise ValueError("Duplicate SKU/date records are not allowed")
    sales = pd.to_numeric(data["sales"], errors="coerce")
    if not np.isfinite(sales.to_numpy(dtype=float)).all() or (sales < 0).any():
        raise ValueError("Sales targets must be finite non-negative numbers")

    for sku_id, sku_data in data.groupby("sku_id"):
        if not sku_data["date"].is_monotonic_increasing:
            raise ValueError(f"Dates for {sku_id} must be in chronological order")

        split_dates = {
            split: sku_data.loc[sku_data["split"] == split, "date"]
            for split in ("train", "validation", "test")
        }
        if any(dates.empty for dates in split_dates.values()):
            raise ValueError(f"{sku_id} must have train, validation, and test rows")
        if not (
            split_dates["train"].max() < split_dates["validation"].min()
            and split_dates["validation"].max() < split_dates["test"].min()
        ):
            raise ValueError(f"Splits for {sku_id} must be chronological and non-overlapping")


def train_all_skus(
    data,
    model_directory=MODEL_DIRECTORY,
    results_path=RESULTS_PATH,
    log_to_mlflow=False,
    storage_backend="local",
    run_id=None,
    log_mlflow_model=False,
    register_model=False,
):
    """Train and evaluate independent SKU models sequentially and save outputs."""
    log_to_mlflow = log_to_mlflow or log_mlflow_model or register_model
    if storage_backend not in {"local", "azure"}:
        raise ValueError("storage_backend must be 'local' or 'azure'")
    validate_splits(data)
    if log_to_mlflow:
        setup_mlflow()

    run_id = get_pipeline_run_id(run_id)
    model_directory, results_path = prepare_output_paths(model_directory, results_path, run_id)

    metrics_rows = []
    logging_rows = []
    model_paths = []
    total_start_time = time.perf_counter()

    for sku_id, sku_data in data.groupby("sku_id", sort=True):
        train_data = sku_data[sku_data["split"] == "train"]
        validation_data = sku_data[sku_data["split"] == "validation"]
        test_data = sku_data[sku_data["split"] == "test"]

        training_start_time = time.perf_counter()
        model = train_sku_model(train_data, validation_data)
        training_seconds = time.perf_counter() - training_start_time

        validation_metrics = evaluate_model(model, validation_data)
        test_metrics = evaluate_model(model, test_data)
        model_path = get_model_path(model_directory, sku_id)
        joblib.dump(model, model_path)
        model_paths.append(model_path)

        if log_to_mlflow:
            logging_rows.append(
                {
                    "sku_id": sku_id,
                    "model": model,
                    "validation_metrics": validation_metrics,
                    "test_metrics": test_metrics,
                    "training_seconds": training_seconds,
                    "model_path": model_path,
                    "comparison_tags": get_model_comparison_tags(sku_data, FEATURE_COLUMNS),
                    "input_example": get_features(train_data).head(3) if log_mlflow_model or register_model else None,
                }
            )

        metrics_rows.append(
            {
                "sku_id": sku_id,
                "pipeline_run_id": run_id,
                "validation_mae": validation_metrics["mae"],
                "validation_rmse": validation_metrics["rmse"],
                "test_mae": test_metrics["mae"],
                "test_rmse": test_metrics["rmse"],
                "test_mape": test_metrics["mape"],
                "test_wape": test_metrics["wape"],
                "training_seconds": training_seconds,
            }
        )

    total_training_seconds = time.perf_counter() - total_start_time
    results = pd.DataFrame(metrics_rows, columns=RESULT_COLUMNS)
    results.to_csv(results_path, index=False)

    if storage_backend == "azure":
        if __package__:
            from .azure_blob_storage import upload_file
        else:
            from azure_blob_storage import upload_file
        for model_path in model_paths:
            upload_file(model_path, "models", f"sequential/{run_id}/{model_path.name}", overwrite=False)
        upload_file(results_path, "results", f"{run_id}/{results_path.name}", overwrite=False)

    for row in logging_rows:
        log_training_result(
            sku_id=row["sku_id"],
            training_method="sequential",
            model=row["model"],
            validation_metrics=row["validation_metrics"],
            test_metrics=row["test_metrics"],
            training_seconds=row["training_seconds"],
            model_path=row["model_path"],
            pipeline_run_id=run_id,
            log_mlflow_model=log_mlflow_model,
            register_model=register_model,
            input_example=row["input_example"],
            comparison_tags=row["comparison_tags"],
        )

    print(f"Pipeline run ID: {run_id}")
    print(f"Metrics saved to: {results_path}")
    print(f"Total SKUs trained: {len(results)}")
    print(f"Average test MAE: {results['test_mae'].mean():.2f}")
    print(f"Average test RMSE: {results['test_rmse'].mean():.2f}")
    print(f"Total sequential training duration: {total_training_seconds:.2f} seconds")
    return results


if __name__ == "__main__":
    import argparse

    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument(
        "--max-skus",
        type=int,
        help="Train only the first N SKUs in sorted order",
    )
    argument_parser.add_argument(
        "--storage-backend",
        choices=("local", "azure"),
        default=os.environ.get("MLOPS_STORAGE_BACKEND", "local"),
        help="Save artifacts locally or upload them to Azure Blob Storage",
    )
    argument_parser.add_argument(
        "--log-mlflow",
        "--mlflow",
        dest="log_mlflow",
        action="store_true",
        help="Log each SKU run to MLflow",
    )
    argument_parser.add_argument(
        "--log-mlflow-model", action="store_true",
        help="Log an MLflow XGBoost model with signature and input example (enables MLflow)",
    )
    argument_parser.add_argument(
        "--register-model", action="store_true",
        help="Register a per-SKU candidate model (enables MLflow model logging)",
    )
    argument_parser.add_argument("--run-id", help="Unique pipeline run ID (or MLOPS_RUN_ID)")
    arguments = argument_parser.parse_args()
    data_path = PROCESSED_DATA_PATH
    if arguments.storage_backend == "azure":
        if __package__:
            from .azure_blob_storage import download_file
        else:
            from azure_blob_storage import download_file
        data_path = download_file(
            "datasets", "processed/processed_sales.csv", data_path
        )
    processed_data = pd.read_csv(data_path, parse_dates=["date"])
    validate_splits(processed_data)
    if arguments.max_skus is not None:
        if arguments.max_skus < 1:
            argument_parser.error("--max-skus must be at least 1")
        sku_ids = sorted(processed_data["sku_id"].unique())[: arguments.max_skus]
        processed_data = processed_data[processed_data["sku_id"].isin(sku_ids)]
    train_all_skus(
        processed_data,
        log_to_mlflow=arguments.log_mlflow,
        storage_backend=arguments.storage_backend,
        run_id=arguments.run_id,
        log_mlflow_model=arguments.log_mlflow_model,
        register_model=arguments.register_model,
    )
