"""Train independent SKU models locally or on an existing Ray cluster."""

import argparse
import os
from pathlib import Path
import tempfile
import time

import joblib
import numpy as np
import pandas as pd
import ray

if __package__:
    from .train_model import (
        FEATURE_COLUMNS,
        MODEL_DIRECTORY,
        PROCESSED_DATA_PATH,
        RESULTS_PATH,
        RESULT_COLUMNS,
        evaluate_model,
        get_features,
        get_model_path,
        get_pipeline_run_id,
        prepare_output_paths,
        train_sku_model,
        validate_splits,
    )
    from .mlflow_tracking import get_model_comparison_tags, log_training_result, setup_mlflow
else:
    from train_model import (
        FEATURE_COLUMNS,
        MODEL_DIRECTORY,
        PROCESSED_DATA_PATH,
        RESULTS_PATH,
        RESULT_COLUMNS,
        evaluate_model,
        get_features,
        get_model_path,
        get_pipeline_run_id,
        prepare_output_paths,
        train_sku_model,
        validate_splits,
    )
    from mlflow_tracking import get_model_comparison_tags, log_training_result, setup_mlflow


PARALLEL_MODEL_DIRECTORY = MODEL_DIRECTORY / "parallel"
PARALLEL_RESULTS_PATH = RESULTS_PATH.parent / "parallel_metrics.csv"
PARALLEL_COMPARISON_PATH = RESULTS_PATH.parent / "parallel_comparison.csv"
PARALLEL_RESULT_COLUMNS = [
    *RESULT_COLUMNS,
    "ray_node_id",
    "ray_node_ip",
    "total_execution_seconds",
]
COMPARISON_COLUMNS = [
    "sku_id",
    "sequential_test_mae",
    "sequential_test_rmse",
    "parallel_test_mae",
    "parallel_test_rmse",
    "predictions_match",
    "metrics_match",
    "maximum_prediction_difference",
]


@ray.remote(num_cpus=1, max_retries=1)
def train_sku_remote(sku_id, train_data, validation_data, test_data):
    """Train and evaluate one SKU model in a Ray worker."""
    try:
        started_at = time.time()
        training_start_time = time.perf_counter()
        model = train_sku_model(train_data, validation_data)
        training_seconds = time.perf_counter() - training_start_time
        finished_at = time.time()
        validation_metrics = evaluate_model(model, validation_data)
        test_metrics = evaluate_model(model, test_data)
        runtime_context = ray.get_runtime_context()
        return {
            "sku_id": sku_id,
            "model": model,
            "validation_metrics": validation_metrics,
            "test_metrics": test_metrics,
            "training_seconds": training_seconds,
            "ray_node_id": str(runtime_context.get_node_id()),
            "ray_node_ip": ray.util.get_node_ip_address(),
            "ray_worker_id": str(runtime_context.get_worker_id()),
            "worker_pid": os.getpid(),
            "started_at": started_at,
            "finished_at": finished_at,
        }
    except Exception as error:
        raise RuntimeError(f"Training failed for {sku_id}: {error}") from error


def run_parallel_training(data, cpu_budget=2, ray_address=None, *, worker_nodes=False):
    """Run SKU tasks and return models, metrics, Ray startup, and task time."""
    if cpu_budget < 1:
        raise ValueError("CPU budget must be at least 1")
    validate_splits(data)
    if ray.is_initialized():
        raise RuntimeError("Ray is already running; shut it down before this local run")

    initialization_start_time = time.perf_counter()
    try:
        if ray_address and not ray_address.startswith("ray://"):
            ray.init(address=ray_address, logging_level="ERROR")
        elif ray_address:
            source_directory = Path(__file__).resolve().parent
            project_directory = source_directory.parent
            ray.init(
                address=ray_address,
                logging_level="ERROR",
                runtime_env={
                    "working_dir": str(project_directory),
                    "excludes": [
                        f"/{path.name}"
                        for path in sorted(project_directory.iterdir())
                        if path != source_directory
                    ] + ["**/__pycache__/", "**/*.pyc"],
                    # Keep both CLI imports and package imports available.
                    "env_vars": {"PYTHONPATH": "src"},
                },
            )
        else:
            ray.init(
                num_cpus=cpu_budget,
                include_dashboard=os.environ.get("RAY_DASHBOARD_ENABLED", "true").lower()
                in {"1", "true", "yes"},
                dashboard_host=os.environ.get("RAY_DASHBOARD_HOST", "127.0.0.1"),
                dashboard_port=int(os.environ.get("RAY_DASHBOARD_PORT", "8265")),
                logging_level="ERROR",
                object_store_memory=100 * 1024 * 1024,
                _temp_dir=str(Path(tempfile.gettempdir()) / "azure-mlops-project-ray"),
            )
    except Exception as error:
        if ray_address:
            message = f"Could not connect to Ray at {ray_address}: {error}"
        else:
            message = f"Could not initialize local Ray with {cpu_budget} CPUs: {error}"
        raise RuntimeError(message) from error
    ray_initialization_seconds = time.perf_counter() - initialization_start_time

    try:
        task_start_time = time.perf_counter()
        if worker_nodes:
            resources = int(ray.cluster_resources().get("mlops_worker", 0))
            if resources < 2:
                raise RuntimeError(f"At least two Ray worker nodes are required; registered: {resources}")
            cpu_budget = min(cpu_budget, resources)
        groups = iter(data.groupby("sku_id", sort=True))
        options = {"resources": {"mlops_worker": 1}, "memory": 128 * 1024**2} if worker_nodes else {}
        pending_references = {}
        parallel_results = {}
        failed_skus = {}
        exhausted = False
        while pending_references or not exhausted:
            while not exhausted and len(pending_references) < cpu_budget:
                group = next(groups, None)
                if group is None:
                    exhausted = True
                    break
                sku_id, sku_data = group
                splits = [sku_data[sku_data["split"] == split] for split in ("train", "validation", "test")]
                task = train_sku_remote.options(name=f"xgboost:{sku_id}", **options) if worker_nodes else train_sku_remote
                reference = task.remote(sku_id, *splits)
                pending_references[reference] = sku_id
            if not pending_references:
                break
            ready_references, _ = ray.wait(list(pending_references), num_returns=1, timeout=120)
            if not ready_references:
                for reference in pending_references:
                    ray.cancel(reference)
                raise RuntimeError("Ray did not complete a SKU task within 120 seconds")
            reference = ready_references[0]
            sku_id = pending_references.pop(reference)
            try:
                parallel_results[sku_id] = ray.get(reference)
            except Exception as error:
                failed_skus[sku_id] = str(error)

        if failed_skus:
            failed_names = ", ".join(sorted(failed_skus))
            first_failed_sku = sorted(failed_skus)[0]
            raise RuntimeError(
                f"Ray training task failures ({len(failed_skus)} SKU(s)): {failed_names}; "
                f"Ray task failed for {first_failed_sku}: {failed_skus[first_failed_sku]}"
            )

        parallel_seconds = time.perf_counter() - task_start_time
        return parallel_results, ray_initialization_seconds, parallel_seconds
    finally:
        ray.shutdown()


def train_all_skus_parallel(
    data=None,
    cpu_budget=2,
    model_directory=PARALLEL_MODEL_DIRECTORY,
    results_path=PARALLEL_RESULTS_PATH,
    ray_address=None,
    log_to_mlflow=False,
    compare_sequential=False,
    comparison_results_path=PARALLEL_COMPARISON_PATH,
    storage_backend="local",
    run_id=None,
    log_mlflow_model=False,
    register_model=False,
):
    """Load processed data if needed, train models, and save parallel outputs."""
    log_to_mlflow = log_to_mlflow or log_mlflow_model or register_model
    if storage_backend not in {"local", "azure"}:
        raise ValueError("storage_backend must be 'local' or 'azure'")
    total_start_time = time.perf_counter()
    if data is None:
        data_path = PROCESSED_DATA_PATH
        if storage_backend == "azure":
            if __package__:
                from .azure_blob_storage import download_file
            else:
                from azure_blob_storage import download_file
            data_path = download_file(
                "datasets", "processed/processed_sales.csv", data_path
            )
        data = pd.read_csv(data_path, parse_dates=["date"])
    validate_splits(data)
    run_id = get_pipeline_run_id(run_id)
    model_directory, results_path = prepare_output_paths(model_directory, results_path, run_id)
    comparison_path = Path(comparison_results_path)
    comparison_path = comparison_path.parent / run_id / comparison_path.name
    if compare_sequential and comparison_path.exists():
        raise FileExistsError(f"Run comparison already exists: {comparison_path}")
    if log_to_mlflow:
        setup_mlflow()

    sequential_models = None
    sequential_metrics = None
    sequential_seconds = None
    if compare_sequential:
        if __package__:
            from .benchmark import run_sequential_workload
        else:
            from benchmark import run_sequential_workload
        sequential_models, sequential_metrics, sequential_seconds = run_sequential_workload(
            data
        )

    parallel_results, initialization_seconds, parallel_seconds = run_parallel_training(
        data, cpu_budget=cpu_budget, ray_address=ray_address
    )

    metrics_rows = []
    logging_rows = []
    model_paths = []
    for sku_id in sorted(parallel_results):
        result = parallel_results[sku_id]
        model_path = get_model_path(model_directory, sku_id)
        joblib.dump(result["model"], model_path)
        model_paths.append(model_path)
        validation_metrics = result["validation_metrics"]
        test_metrics = result["test_metrics"]
        if log_to_mlflow:
            sku_data = data[data["sku_id"] == sku_id]
            train_data = sku_data[sku_data["split"] == "train"]
            logging_rows.append(
                {
                    "sku_id": sku_id,
                    "model": result["model"],
                    "validation_metrics": validation_metrics,
                    "test_metrics": test_metrics,
                    "training_seconds": result["training_seconds"],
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
                "training_seconds": result["training_seconds"],
                "ray_node_id": result["ray_node_id"],
                "ray_node_ip": result["ray_node_ip"],
            }
        )

    if compare_sequential:
        if __package__:
            from .benchmark import compare_predictions
        else:
            from benchmark import compare_predictions
        predictions_match, metrics_match, maximum_difference = compare_predictions(
            data, sequential_models, parallel_results
        )
        comparison_rows = []
        for sku_id in sorted(parallel_results):
            test_data = data[(data["sku_id"] == sku_id) & (data["split"] == "test")]
            sequential_predictions = sequential_models[sku_id].predict(
                get_features(test_data)
            )
            parallel_predictions = parallel_results[sku_id]["model"].predict(
                get_features(test_data)
            )
            sequential_test_metrics = sequential_metrics[sku_id]["test"]
            parallel_test_metrics = parallel_results[sku_id]["test_metrics"]
            comparison_rows.append(
                {
                    "sku_id": sku_id,
                    "sequential_test_mae": sequential_test_metrics["mae"],
                    "sequential_test_rmse": sequential_test_metrics["rmse"],
                    "parallel_test_mae": parallel_test_metrics["mae"],
                    "parallel_test_rmse": parallel_test_metrics["rmse"],
                    "predictions_match": bool(
                        np.allclose(
                            sequential_predictions,
                            parallel_predictions,
                            rtol=1e-5,
                            atol=1e-5,
                        )
                    ),
                    "metrics_match": all(
                        np.isclose(
                            sequential_test_metrics[metric_name],
                            parallel_test_metrics[metric_name],
                            rtol=1e-5,
                            atol=1e-5,
                            equal_nan=True,
                        )
                        for metric_name in ("mae", "rmse", "mape", "wape")
                    ),
                    "maximum_prediction_difference": float(
                        np.abs(sequential_predictions - parallel_predictions).max()
                    ),
                }
            )
        comparison_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(comparison_rows, columns=COMPARISON_COLUMNS).to_csv(
            comparison_path, index=False
        )
        print(f"Sequential duration: {sequential_seconds:.2f} seconds")
        print(f"Predictions match within tolerance: {predictions_match}")
        print(f"Metrics match within tolerance: {metrics_match}")
        print(f"Maximum prediction difference: {maximum_difference:.8f}")

    total_execution_seconds = time.perf_counter() - total_start_time
    for row in metrics_rows:
        row["total_execution_seconds"] = total_execution_seconds

    results = pd.DataFrame(metrics_rows, columns=PARALLEL_RESULT_COLUMNS)
    results.to_csv(results_path, index=False)

    if storage_backend == "azure":
        if __package__:
            from .azure_blob_storage import upload_file
        else:
            from azure_blob_storage import upload_file
        for model_path in model_paths:
            upload_file(model_path, "models", f"parallel/{run_id}/{model_path.name}", overwrite=False)
        upload_file(results_path, "results", f"{run_id}/{results_path.name}", overwrite=False)
        if compare_sequential:
            upload_file(comparison_path, "results", f"{run_id}/{comparison_path.name}", overwrite=False)

    for row in logging_rows:
        log_training_result(
            sku_id=row["sku_id"],
            training_method="parallel",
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
    print(f"Total SKUs trained in parallel: {len(results)}")
    print(f"Ray initialization overhead: {initialization_seconds:.2f} seconds")
    print(f"Parallel task duration: {parallel_seconds:.2f} seconds")
    print(f"Total execution time: {total_execution_seconds:.2f} seconds")
    print(f"Average test MAE: {results['test_mae'].mean():.2f}")
    print(f"Average test RMSE: {results['test_rmse'].mean():.2f}")
    return results


def main():
    """Run parallel training, optionally limiting the number of SKUs."""
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("--cpu-budget", type=int, default=2)
    argument_parser.add_argument("--sku-limit", type=int)
    argument_parser.add_argument("--sku-ids", nargs="+")
    argument_parser.add_argument(
        "--ray-address",
        default=os.environ.get("RAY_ADDRESS"),
        help="Connect to an existing Ray cluster, for example ray://host:10001",
    )
    argument_parser.add_argument(
        "--model-directory", default=str(PARALLEL_MODEL_DIRECTORY)
    )
    argument_parser.add_argument("--results-path", default=str(PARALLEL_RESULTS_PATH))
    argument_parser.add_argument(
        "--comparison-results-path", default=str(PARALLEL_COMPARISON_PATH)
    )
    argument_parser.add_argument(
        "--compare-sequential",
        action="store_true",
        help="Compare Ray predictions and metrics with sequential training",
    )
    argument_parser.add_argument(
        "--mlflow", action="store_true", help="Log each SKU run to MLflow"
    )
    argument_parser.add_argument(
        "--storage-backend",
        choices=("local", "azure"),
        default=os.environ.get("MLOPS_STORAGE_BACKEND", "local"),
        help="Save artifacts locally or upload them to Azure Blob Storage",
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
    if arguments.sku_ids:
        available_skus = set(processed_data["sku_id"].unique())
        missing_skus = sorted(set(arguments.sku_ids) - available_skus)
        if missing_skus:
            argument_parser.error(f"Requested SKUs were not found: {missing_skus}")
        processed_data = processed_data[
            processed_data["sku_id"].isin(arguments.sku_ids)
        ]
    elif arguments.sku_limit is not None:
        sku_ids = sorted(processed_data["sku_id"].unique())[: arguments.sku_limit]
        processed_data = processed_data[processed_data["sku_id"].isin(sku_ids)]
    train_all_skus_parallel(
        processed_data,
        cpu_budget=arguments.cpu_budget,
        model_directory=arguments.model_directory,
        results_path=arguments.results_path,
        ray_address=arguments.ray_address,
        log_to_mlflow=arguments.mlflow,
        compare_sequential=arguments.compare_sequential,
        comparison_results_path=arguments.comparison_results_path,
        storage_backend=arguments.storage_backend,
        run_id=arguments.run_id,
        log_mlflow_model=arguments.log_mlflow_model,
        register_model=arguments.register_model,
    )


if __name__ == "__main__":
    main()
