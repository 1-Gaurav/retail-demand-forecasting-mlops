"""Compare sequential and Ray model training on the same SKU data."""

import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd

if __package__:
    from .train_model import (
        PROCESSED_DATA_PATH,
        evaluate_model,
        get_features,
        get_pipeline_run_id,
        train_sku_model,
        validate_splits,
    )
    from .train_parallel import run_parallel_training
else:
    from train_model import (
        PROCESSED_DATA_PATH,
        evaluate_model,
        get_features,
        get_pipeline_run_id,
        train_sku_model,
        validate_splits,
    )
    from train_parallel import run_parallel_training


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_RESULTS_PATH = PROJECT_ROOT / "results" / "benchmark.csv"


def calculate_speedup(sequential_seconds, parallel_seconds):
    """Calculate the sequential-to-parallel elapsed-time ratio."""
    if sequential_seconds <= 0 or parallel_seconds <= 0:
        raise ValueError("Sequential and parallel durations must be positive")
    return sequential_seconds / parallel_seconds


def run_sequential_workload(data):
    """Train and evaluate models serially without saving model artifacts."""
    validate_splits(data)
    models = {}
    metrics = {}
    start_time = time.perf_counter()

    for sku_id, sku_data in data.groupby("sku_id", sort=True):
        train_data = sku_data[sku_data["split"] == "train"]
        validation_data = sku_data[sku_data["split"] == "validation"]
        test_data = sku_data[sku_data["split"] == "test"]
        model = train_sku_model(train_data, validation_data)
        metrics[sku_id] = {
            "validation": evaluate_model(model, validation_data),
            "test": evaluate_model(model, test_data),
        }
        models[sku_id] = model

    return models, metrics, time.perf_counter() - start_time


def compare_predictions(data, sequential_models, parallel_results, tolerance=1e-5):
    """Check whether sequential and Ray models make equivalent test predictions."""
    all_predictions_match = True
    maximum_difference = 0.0
    all_metrics_match = True

    for sku_id, sku_data in data.groupby("sku_id", sort=True):
        test_data = sku_data[sku_data["split"] == "test"]
        sequential_predictions = sequential_models[sku_id].predict(get_features(test_data))
        parallel_predictions = parallel_results[sku_id]["model"].predict(
            get_features(test_data)
        )
        difference = np.abs(sequential_predictions - parallel_predictions)
        maximum_difference = max(maximum_difference, float(difference.max()))
        if not np.allclose(
            sequential_predictions, parallel_predictions, rtol=tolerance, atol=tolerance
        ):
            all_predictions_match = False

        sequential_test_metrics = evaluate_model(sequential_models[sku_id], test_data)
        parallel_test_metrics = parallel_results[sku_id]["test_metrics"]
        for metric_name in ("mae", "rmse", "mape", "wape"):
            if not np.isclose(
                sequential_test_metrics[metric_name],
                parallel_test_metrics[metric_name],
                rtol=tolerance,
                atol=tolerance,
                equal_nan=True,
            ):
                all_metrics_match = False

    return all_predictions_match, all_metrics_match, maximum_difference


def run_benchmark(
    data,
    cpu_budget=2,
    number_of_skus=3,
    results_path=BENCHMARK_RESULTS_PATH,
    run_id=None,
):
    """Run separate sequential and Ray workloads and save a comparison row."""
    if number_of_skus < 1:
        raise ValueError("Number of SKUs must be at least 1")
    sku_ids = sorted(data["sku_id"].unique())[:number_of_skus]
    benchmark_data = data[data["sku_id"].isin(sku_ids)].copy()
    if len(sku_ids) != number_of_skus:
        raise ValueError("The dataset contains fewer SKUs than requested")
    validate_splits(benchmark_data)

    run_id = get_pipeline_run_id(run_id)
    results_path = Path(results_path)
    results_path = results_path.parent / run_id / results_path.name
    results_path.parent.mkdir(parents=True, exist_ok=False)
    sequential_models, _, sequential_seconds = run_sequential_workload(benchmark_data)
    parallel_results, ray_initialization_seconds, parallel_seconds = run_parallel_training(
        benchmark_data, cpu_budget=cpu_budget
    )
    predictions_match, metrics_match, maximum_difference = compare_predictions(
        benchmark_data, sequential_models, parallel_results
    )

    measurement_notes = (
        "Same selected SKUs, features, chronological splits, model settings, and seed. "
        "Sequential and parallel runs were separate; neither saves models. Sequential "
        "duration covers fit and validation/test evaluation. Parallel duration covers "
        "task submission through completion, including Ray scheduling and data transfer, "
        "but excludes the separately measured Ray initialization time. Each XGBoost model "
        "uses one thread; Ray limits concurrent tasks to the configured CPU budget."
    )
    benchmark_results = pd.DataFrame(
        [
            {
                "pipeline_run_id": run_id,
                "number_of_skus": len(sku_ids),
                "cpu_budget": cpu_budget,
                "sequential_seconds": sequential_seconds,
                "parallel_seconds": parallel_seconds,
                "ray_initialization_overhead_seconds": ray_initialization_seconds,
                "speedup": calculate_speedup(sequential_seconds, parallel_seconds),
                "predictions_match": predictions_match,
                "metrics_match": metrics_match,
                "maximum_prediction_difference": maximum_difference,
                "measurement_notes": measurement_notes,
            }
        ]
    )

    results_path = Path(results_path)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    benchmark_results.to_csv(results_path, index=False)
    print(f"Pipeline run ID: {run_id}")
    print(f"Benchmark SKUs: {len(sku_ids)}")
    print(f"Sequential duration: {sequential_seconds:.2f} seconds")
    print(f"Parallel duration (excluding Ray startup): {parallel_seconds:.2f} seconds")
    print(f"Ray initialization overhead: {ray_initialization_seconds:.2f} seconds")
    print(f"Speedup: {benchmark_results.loc[0, 'speedup']:.2f}x")
    print(f"Predictions match within tolerance: {predictions_match}")
    print(f"Metrics match within tolerance: {metrics_match}")
    return benchmark_results


def main():
    """Benchmark the first few SKUs by default; accept larger runs explicitly."""
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("--cpu-budget", type=int, default=2)
    argument_parser.add_argument("--skus", type=int, default=3)
    argument_parser.add_argument("--run-id", help="Unique pipeline run ID (or MLOPS_RUN_ID)")
    arguments = argument_parser.parse_args()
    processed_data = pd.read_csv(PROCESSED_DATA_PATH, parse_dates=["date"])
    run_benchmark(
        processed_data,
        cpu_budget=arguments.cpu_budget,
        number_of_skus=arguments.skus,
        run_id=arguments.run_id,
    )


if __name__ == "__main__":
    main()
