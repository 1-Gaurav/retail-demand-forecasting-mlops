"""Small helpers for logging SKU training results to MLflow."""

import os
import math
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import mlflow


DEFAULT_TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT_NAME = "sku-sales-forecasting"
COMPARISON_TAGS = ("dataset_fingerprint", "feature_schema_fingerprint", "split_fingerprint")


def get_model_comparison_tags(data, feature_columns):
    """Fingerprint one SKU's actual data, feature types, and dated split labels."""
    if data["sku_id"].isna().any() or data["sku_id"].nunique() != 1:
        raise ValueError("Comparison fingerprints require exactly one SKU")
    data = data.sort_values("date").copy()
    data["date"] = data["date"].dt.strftime("%Y-%m-%dT%H:%M:%S.%f%z")
    dataset = data[["date", "sales", *feature_columns]].to_csv(index=False, float_format="%.17g")
    splits = data[["date", "split"]].to_csv(index=False)
    schema = json.dumps([(name, str(data[name].dtype)) for name in feature_columns])
    return {
        name: hashlib.sha256(value.encode("utf-8")).hexdigest()
        for name, value in zip(COMPARISON_TAGS, (dataset, schema, splits))
    }


def metric_is_defined(value):
    """Treat absent, nonnumeric, and nonfinite metrics as undefined."""
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def select_best_model(runs, sku_id, comparison_tags):
    """Choose a compatible finished run; do not update registry aliases."""
    if any(not (comparison_tags or {}).get(name) for name in COMPARISON_TAGS):
        raise ValueError("Selection requires dataset, feature schema, and split fingerprints")
    candidates = []
    for run in runs:
        tags = run.data.tags
        rmse = run.data.metrics.get("validation_rmse")
        if (
            run.info.status == "FINISHED"
            and tags.get("sku_id") == sku_id
            and all(tags.get(name) == comparison_tags[name] for name in COMPARISON_TAGS)
            and tags.get("validation_rmse_status") != "undefined"
            and metric_is_defined(rmse)
            and float(rmse) >= 0
        ):
            candidates.append(run)
    # Run IDs provide a stable tie-break independent of the input/search order.
    return min(
        candidates,
        key=lambda run: (float(run.data.metrics["validation_rmse"]), run.info.run_id),
        default=None,
    )


def setup_mlflow(tracking_uri=None, experiment_name=EXPERIMENT_NAME):
    """Configure the tracking server and select or create the experiment."""
    tracking_uri = (
        tracking_uri
        or os.environ.get("MLFLOW_TRACKING_URI")
        or DEFAULT_TRACKING_URI
    )

    try:
        mlflow.set_tracking_uri(tracking_uri)
        experiment = mlflow.set_experiment(experiment_name)
    except Exception as error:
        raise RuntimeError(
            f"Could not configure MLflow at {tracking_uri}: {error}. "
            "Check the tracking URI and make sure the MLflow server is running."
        ) from error

    return experiment.experiment_id


def log_training_result(
    sku_id,
    training_method,
    model,
    validation_metrics,
    test_metrics,
    training_seconds,
    model_path,
    pipeline_run_id=None,
    log_mlflow_model=False,
    register_model=False,
    input_example=None,
    comparison_tags=None,
):
    """Log a SKU result, optionally package XGBoost and register a candidate."""
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"Model artifact does not exist: {model_path}")
    log_mlflow_model = log_mlflow_model or register_model
    if log_mlflow_model and (input_example is None or input_example.empty):
        raise ValueError("MLflow model logging requires a non-empty feature input example")
    if register_model and any(not (comparison_tags or {}).get(name) for name in COMPARISON_TAGS):
        raise ValueError("Registration requires dataset, feature schema, and split fingerprints")

    model_parameters = model.get_params()
    parameters_to_log = {
        "n_estimators": model_parameters["n_estimators"],
        "max_depth": model_parameters["max_depth"],
        "learning_rate": model_parameters["learning_rate"],
        "random_state": model_parameters["random_state"],
    }
    metrics_to_log = {
        "validation_mae": validation_metrics.get("mae"),
        "validation_rmse": validation_metrics.get("rmse"),
        "test_mae": test_metrics.get("mae"),
        "test_rmse": test_metrics.get("rmse"),
        "test_mape": test_metrics.get("mape"),
        "test_wape": test_metrics.get("wape"),
        "training_seconds": training_seconds,
    }
    if "wape" in validation_metrics:
        metrics_to_log["validation_wape"] = validation_metrics["wape"]
    run_name = f"{sku_id}_{training_method}"

    try:
        with mlflow.start_run(run_name=run_name) as run:
            mlflow.set_tags(
                {
                    "sku_id": str(sku_id),
                    "training_method": training_method,
                    "algorithm": "XGBoost",
                }
            )
            if pipeline_run_id is not None:
                mlflow.set_tag("pipeline_run_id", pipeline_run_id)
            if comparison_tags:
                mlflow.set_tags({
                    name: comparison_tags[name]
                    for name in COMPARISON_TAGS if name in comparison_tags
                })
            for name, value in metrics_to_log.items():
                if not metric_is_defined(value):
                    mlflow.set_tag(f"{name}_status", "undefined")
            mlflow.log_params(parameters_to_log)
            mlflow.log_metrics(
                {name: float(value) for name, value in metrics_to_log.items() if metric_is_defined(value)}
            )
            mlflow.log_artifact(str(model_path), artifact_path="model")
            if log_mlflow_model:
                from mlflow import xgboost as mlflow_xgboost
                from mlflow.models import infer_signature

                predictions = model.predict(input_example)
                model_info = mlflow_xgboost.log_model(
                    xgb_model=model,
                    name="forecast_model",
                    model_format="ubj",
                    input_example=input_example,
                    signature=infer_signature(input_example, predictions),
                    pip_requirements=[
                        f"{package}=={version(package)}"
                        for package in ("mlflow", "xgboost", "numpy", "pandas", "scikit-learn", "scipy")
                    ],
                )
                mlflow.set_tag("mlflow_model_uri", model_info.model_uri)
                if register_model:
                    model_name = f"sku_sales_{sku_id}"
                    model_version = mlflow.register_model(model_info.model_uri, model_name)
                    client = mlflow.MlflowClient()
                    mlflow.set_tags(
                        {
                            "registered_model_name": model_name,
                            "registered_model_version": str(model_version.version),
                            "registered_model_uri": f"models:/{model_name}/{model_version.version}",
                        }
                    )
                    client.set_registered_model_alias(model_name, "candidate", model_version.version)
        return run.info.run_id
    except Exception as error:
        raise RuntimeError(f"Could not log MLflow run {run_name}: {error}") from error
