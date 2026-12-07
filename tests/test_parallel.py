"""Small tests for Ray parallel training and benchmarking helpers."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import Mock
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
import pytest
import ray

from src.preprocess_data import add_chronological_splits
from src.train_model import FEATURE_COLUMNS
from src.train_parallel import train_all_skus_parallel, run_parallel_training
from src.benchmark import calculate_speedup, compare_predictions, run_sequential_workload


def make_small_data(number_of_skus=3):
    rows = []
    for sku_number in range(1, number_of_skus + 1):
        for day_number in range(40):
            rows.append(
                {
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
            )
    return add_chronological_splits(pd.DataFrame(rows))


def test_ray_trains_skus_saves_independent_models_and_matches_sequential(tmp_path):
    small_data = make_small_data()
    sequential_models, _, _ = run_sequential_workload(small_data)
    model_directory = tmp_path / "models" / "parallel"
    results_path = tmp_path / "results" / "parallel_metrics.csv"
    comparison_path = tmp_path / "results" / "parallel_comparison.csv"

    results = train_all_skus_parallel(
        small_data,
        cpu_budget=2,
        model_directory=model_directory,
        results_path=results_path,
        compare_sequential=True,
        comparison_results_path=comparison_path,
    )

    run_id = results["pipeline_run_id"].iloc[0]
    saved_models = {
        sku_id: joblib.load(model_directory / run_id / f"{sku_id}.joblib")
        for sku_id in sorted(small_data["sku_id"].unique())
    }
    parallel_results = {
        row["sku_id"]: {
            "model": saved_models[row["sku_id"]],
            "test_metrics": {
                "mae": row["test_mae"],
                "rmse": row["test_rmse"],
                "mape": row["test_mape"],
                "wape": row["test_wape"],
            },
        }
        for _, row in results.iterrows()
    }
    predictions_match, metrics_match, maximum_difference = compare_predictions(
        small_data, sequential_models, parallel_results
    )

    assert set(results["sku_id"]) == {"SKU_001", "SKU_002", "SKU_003"}
    assert all(saved_models[first] is not saved_models[second] for first, second in [
        ("SKU_001", "SKU_002"), ("SKU_001", "SKU_003"), ("SKU_002", "SKU_003")
    ])
    assert list(pd.read_csv(results_path.parent / run_id / results_path.name).columns) == [
        "sku_id",
        "pipeline_run_id",
        "validation_mae",
        "validation_rmse",
        "test_mae",
        "test_rmse",
        "test_mape",
        "test_wape",
        "training_seconds",
        "ray_node_id",
        "ray_node_ip",
        "total_execution_seconds",
    ]
    comparison = pd.read_csv(comparison_path.parent / run_id / comparison_path.name)
    assert set(comparison["sku_id"]) == {"SKU_001", "SKU_002", "SKU_003"}
    assert comparison["predictions_match"].all()
    assert comparison["metrics_match"].all()
    assert results["ray_node_id"].astype(str).str.len().gt(0).all()
    assert results["ray_node_ip"].astype(str).str.len().gt(0).all()
    assert (results["total_execution_seconds"] > 0).all()
    assert predictions_match
    assert metrics_match
    assert maximum_difference <= 1e-5
    assert not ray.is_initialized()


def test_ray_task_failure_names_the_sku():
    invalid_data = make_small_data(number_of_skus=1)
    invalid_data["lag_1"] = invalid_data["lag_1"].astype(object)
    invalid_data.loc[invalid_data["split"] == "train", "lag_1"] = "invalid"

    with pytest.raises(RuntimeError, match="Ray task failed for SKU_001"):
        run_parallel_training(invalid_data, cpu_budget=1)

    assert not ray.is_initialized()


def test_remote_ray_address_is_used(monkeypatch):
    small_data = make_small_data(number_of_skus=1)
    ray_init = Mock(side_effect=RuntimeError("connection unavailable"))
    monkeypatch.setattr(ray, "init", ray_init)

    with pytest.raises(
        RuntimeError,
        match="Could not connect to Ray at ray://ray-head:10001",
    ):
        run_parallel_training(small_data, ray_address="ray://ray-head:10001")

    ray_init.assert_called_once()
    options = ray_init.call_args.kwargs
    assert options["address"] == "ray://ray-head:10001"
    assert options["logging_level"] == "ERROR"
    assert options["runtime_env"]["working_dir"] == str(Path(__file__).resolve().parents[1])
    assert options["runtime_env"]["env_vars"] == {"PYTHONPATH": "src"}


def test_local_ray_initialization_enables_inspectable_dashboard(monkeypatch):
    ray_init = Mock(side_effect=RuntimeError("local initialization unavailable"))
    monkeypatch.setattr(ray, "init", ray_init)
    with pytest.raises(RuntimeError, match="Could not initialize local Ray with 2 CPUs"):
        run_parallel_training(make_small_data(1), cpu_budget=2)
    ray_init.assert_called_once_with(
        num_cpus=2,
        include_dashboard=True,
        dashboard_host="127.0.0.1",
        dashboard_port=8265,
        logging_level="ERROR",
        object_store_memory=100 * 1024 * 1024,
        _temp_dir=str(Path(tempfile.gettempdir()) / "azure-mlops-project-ray"),
    )


def test_remote_connection_collects_results_and_disconnects(monkeypatch):
    from src import train_parallel

    ray_init = Mock()
    shutdown = Mock()
    reference = object()
    result = {"sku_id": "SKU_001"}
    remote_task = Mock(return_value=reference)
    monkeypatch.setattr(ray, "init", ray_init)
    monkeypatch.setattr(ray, "shutdown", shutdown)
    monkeypatch.setattr(ray, "wait", Mock(return_value=([reference], [])))
    monkeypatch.setattr(ray, "get", Mock(return_value=result))
    monkeypatch.setattr(train_parallel.train_sku_remote, "remote", remote_task)

    results, initialization_seconds, task_seconds = run_parallel_training(
        make_small_data(1), ray_address="ray://ray-head:10001"
    )

    assert results == {"SKU_001": result}
    assert initialization_seconds >= 0
    assert task_seconds >= 0
    assert "runtime_env" in ray_init.call_args.kwargs
    remote_task.assert_called_once()
    shutdown.assert_called_once()


def test_remote_source_package_supports_cli_and_package_imports(monkeypatch, tmp_path):
    from ray._private.runtime_env.packaging import create_package

    ray_init = Mock(side_effect=RuntimeError("inspection only"))
    monkeypatch.setattr(ray, "init", ray_init)
    with pytest.raises(RuntimeError, match="Could not connect to Ray"):
        run_parallel_training(make_small_data(1), ray_address="ray://ray-head:10001")
    runtime_env = ray_init.call_args.kwargs["runtime_env"]
    serialized_task = tmp_path / "task.pkl"
    # Like the Job's script entry point, this imports helpers as train_model.
    driver_code = """
from pathlib import Path
import runpy
import sys
from ray import cloudpickle

driver = runpy.run_path(sys.argv[1], run_name="training_driver")
task = driver["train_sku_remote"]._function
assert task.__globals__["train_sku_model"].__module__ == "train_model"
Path(sys.argv[2]).write_bytes(cloudpickle.dumps(task))
"""
    subprocess.run(
        [sys.executable, "-B", "-c", driver_code,
         str(Path(runtime_env["working_dir"]) / "src" / "train_parallel.py"),
         str(serialized_task)],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(Path(runtime_env["working_dir"]) / "src")},
        check=True, capture_output=True, text=True, timeout=60,
    )
    load_task = """
from pathlib import Path
import sys
from ray import cloudpickle

task = cloudpickle.loads(Path(sys.argv[1]).read_bytes())
helper = task.__globals__["train_sku_model"]
assert Path(helper.__code__.co_filename).resolve() == Path.cwd() / "src" / "train_model.py"
"""
    missing_source = subprocess.run(
        [sys.executable, "-B", "-c", load_task, str(serialized_task)],
        cwd=tmp_path, env={**os.environ, "PYTHONPATH": ""},
        capture_output=True, text=True, timeout=60,
    )
    assert missing_source.returncode != 0
    assert "ModuleNotFoundError: No module named 'train_model'" in missing_source.stderr

    archive = tmp_path / "source.zip"
    create_package(
        runtime_env["working_dir"], archive,
        include_gitignore=True, excludes=runtime_env["excludes"],
    )
    worker_directory = tmp_path / "worker"
    with ZipFile(archive) as package:
        names = package.namelist()
        assert names
        assert all(name.startswith("src/") and "__pycache__" not in name for name in names)
        source_directory = Path(runtime_env["working_dir"]) / "src"
        for source in source_directory.glob("*.py"):
            assert package.read(f"src/{source.name}") == source.read_bytes()
        package.extractall(worker_directory)

    # Simulate a fresh worker process with only the staged project on its path.
    code = """
import importlib
from pathlib import Path
import sys

root = Path.cwd().resolve()
for prefix in ("", "src."):
    for name in ("train_parallel", "train_model", "mlflow_tracking", "azure_blob_storage", "benchmark", "preprocess_data", "ingest_data"):
        module = importlib.import_module(prefix + name)
        assert Path(module.__file__).resolve() == root / "src" / (name + ".py")
assert not any("azure-mlops-project/src" in path for path in sys.path)
"""
    environment = {
        **os.environ,
        **runtime_env["env_vars"],
        "PYTHONDONTWRITEBYTECODE": "1",
        "MLFLOW_DISABLE_AGENT_HINT": "1",
    }
    subprocess.run(
        [sys.executable, "-B", "-c", code],
        cwd=worker_directory, env=environment, check=True,
        capture_output=True, text=True, timeout=60,
    )
    subprocess.run(
        [sys.executable, "-B", "-c", load_task, str(serialized_task)],
        cwd=worker_directory, env=environment, check=True,
        capture_output=True, text=True, timeout=60,
    )


def test_model_features_exclude_target_and_sku_fields():
    assert "date" not in FEATURE_COLUMNS
    assert "sku_id" not in FEATURE_COLUMNS
    assert "sales" not in FEATURE_COLUMNS


def test_speedup_calculation():
    assert calculate_speedup(100, 40) == pytest.approx(2.5)


def test_speedup_requires_positive_durations():
    with pytest.raises(ValueError, match="durations must be positive"):
        calculate_speedup(10, 0)


@pytest.mark.parametrize("bad_sku", [None, "../escape"])
def test_parallel_rejects_bad_skus_before_starting_ray(monkeypatch, tmp_path, bad_sku):
    data = make_small_data(1)
    data["sku_id"] = bad_sku
    initialize = Mock()
    monkeypatch.setattr(ray, "init", initialize)
    with pytest.raises(ValueError, match="SKU"):
        train_all_skus_parallel(data, model_directory=tmp_path / "models", results_path=tmp_path / "metrics.csv")
    initialize.assert_not_called()
    assert not (tmp_path / "models").exists()


def test_parallel_run_outputs_and_uploads_are_isolated(monkeypatch, tmp_path):
    from src import train_parallel
    data = make_small_data(1)
    models, metrics, _ = run_sequential_workload(data)
    remote_results = {"SKU_001": {"model": models["SKU_001"],
        "validation_metrics": metrics["SKU_001"]["validation"],
        "test_metrics": metrics["SKU_001"]["test"], "training_seconds": 0.1,
        "ray_node_id": "local-test", "ray_node_ip": "127.0.0.1"}}
    monkeypatch.setattr(train_parallel, "run_parallel_training", Mock(return_value=(remote_results, 0.1, 0.2)))
    upload = Mock()
    monkeypatch.setattr("src.azure_blob_storage.upload_file", upload)
    for run_id in ("first", "second"):
        results = train_all_skus_parallel(data, model_directory=tmp_path / "models",
            results_path=tmp_path / "metrics.csv", comparison_results_path=tmp_path / "comparison.csv",
            storage_backend="azure", compare_sequential=True, run_id=run_id)
        assert results["pipeline_run_id"].tolist() == [run_id]
        assert (tmp_path / "models" / run_id / "SKU_001.joblib").exists()
        assert (tmp_path / run_id / "metrics.csv").exists()
        assert (tmp_path / run_id / "comparison.csv").exists()
    assert [call.args[2] for call in upload.call_args_list] == [
        "parallel/first/SKU_001.joblib", "first/metrics.csv", "first/comparison.csv",
        "parallel/second/SKU_001.joblib", "second/metrics.csv", "second/comparison.csv"]
    assert all(call.kwargs["overwrite"] is False for call in upload.call_args_list)
    with pytest.raises(FileExistsError):
        train_all_skus_parallel(data, model_directory=tmp_path / "models",
            results_path=tmp_path / "metrics.csv", run_id="first")


def test_zero_sales_models_compare_with_undefined_metrics():
    data = make_small_data(1)
    data["sales"] = 0
    models, metrics, _ = run_sequential_workload(data)
    parallel = {"SKU_001": {"model": models["SKU_001"], "test_metrics": metrics["SKU_001"]["test"]}}
    assert compare_predictions(data, models, parallel) == (True, True, 0.0)



def test_benchmark_metrics_are_isolated_by_run(monkeypatch, tmp_path):
    from src import benchmark
    data = make_small_data(1)
    models, metrics, _ = run_sequential_workload(data)
    remote = {"SKU_001": {"model": models["SKU_001"], "test_metrics": metrics["SKU_001"]["test"]}}
    monkeypatch.setattr(benchmark, "run_parallel_training", Mock(return_value=(remote, 0.1, 0.2)))
    first = benchmark.run_benchmark(data, number_of_skus=1, results_path=tmp_path / "benchmark.csv", run_id="first")
    original = (tmp_path / "first" / "benchmark.csv").read_bytes()
    second = benchmark.run_benchmark(data, number_of_skus=1, results_path=tmp_path / "benchmark.csv", run_id="second")
    assert first["pipeline_run_id"].tolist() == ["first"]
    assert second["pipeline_run_id"].tolist() == ["second"]
    assert (tmp_path / "first" / "benchmark.csv").read_bytes() == original
    assert (tmp_path / "second" / "benchmark.csv").exists()
    with pytest.raises(FileExistsError):
        benchmark.run_benchmark(data, number_of_skus=1, results_path=tmp_path / "benchmark.csv", run_id="first")
