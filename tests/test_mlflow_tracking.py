"""Tests for local MLflow setup and training integrations."""

from types import SimpleNamespace
from unittest.mock import Mock

import joblib
import mlflow
import numpy as np
import pandas as pd
import pytest
from mlflow.tracking import MlflowClient

from src.mlflow_tracking import (
    DEFAULT_TRACKING_URI,
    EXPERIMENT_NAME,
    log_training_result,
    get_model_comparison_tags,
    select_best_model,
    setup_mlflow,
)
from src.preprocess_data import add_chronological_splits
from src.train_model import FEATURE_COLUMNS, get_features, train_all_skus, train_sku_model
from src.train_parallel import train_all_skus_parallel


@pytest.fixture(scope="module")
def small_data():
    rows = []
    for sku_number in range(1, 3):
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


@pytest.fixture(scope="module")
def trained_model(small_data):
    sku = small_data[small_data["sku_id"] == "SKU_001"]
    return train_sku_model(sku[sku["split"] == "train"], sku[sku["split"] == "validation"])


@pytest.fixture
def model_artifact(trained_model, tmp_path):
    path = tmp_path / "SKU_001.joblib"
    joblib.dump(trained_model, path)
    return path


@pytest.fixture
def tracking_uri(tmp_path, monkeypatch):
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    previous_tracking_uri = mlflow.get_tracking_uri()
    previous_registry_uri = mlflow.get_registry_uri()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("MLFLOW_REGISTRY_URI", uri)
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    mlflow.create_experiment(EXPERIMENT_NAME, artifact_location=(tmp_path / "artifacts").as_uri())
    setup_mlflow()
    yield uri
    mlflow.end_run()
    mlflow.set_tracking_uri(previous_tracking_uri)
    mlflow.set_registry_uri(previous_registry_uri)


def test_tracking_configuration_and_experiment_creation(tracking_uri):
    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)

    assert mlflow.get_tracking_uri() == tracking_uri
    assert experiment is not None
    assert experiment.name == "sku-sales-forecasting"
    assert DEFAULT_TRACKING_URI == "http://127.0.0.1:5000"


def test_parameters_tags_metrics_and_model_artifact_are_logged(
    tracking_uri, small_data, tmp_path, trained_model
):
    model = trained_model
    model_path = tmp_path / "SKU_001.joblib"
    joblib.dump(model, model_path)

    run_id = log_training_result(
        sku_id="SKU_001",
        training_method="sequential",
        model=model,
        validation_metrics={"mae": 1.1, "rmse": 1.2},
        test_metrics={"mae": 1.3, "rmse": 1.4, "mape": 5.0, "wape": 4.0},
        training_seconds=0.25,
        model_path=model_path,
    )

    client = MlflowClient(tracking_uri)
    run = client.get_run(run_id)
    artifact_names = {artifact.path for artifact in client.list_artifacts(run_id, "model")}
    assert run.info.run_name == "SKU_001_sequential"
    assert run.data.tags["sku_id"] == "SKU_001"
    assert run.data.tags["training_method"] == "sequential"
    assert run.data.tags["algorithm"] == "XGBoost"
    assert run.data.params["n_estimators"] == "100"
    assert run.data.params["max_depth"] == "4"
    assert run.data.params["learning_rate"] == "0.1"
    assert run.data.params["random_state"] == "42"
    assert run.data.metrics["validation_mae"] == pytest.approx(1.1)
    assert run.data.metrics["test_wape"] == pytest.approx(4.0)
    assert run.data.metrics["training_seconds"] == pytest.approx(0.25)
    assert "model/SKU_001.joblib" in artifact_names


def test_missing_model_artifact_has_a_clear_error(tracking_uri, tmp_path):
    with pytest.raises(FileNotFoundError, match="Model artifact does not exist"):
        log_training_result(
            sku_id="SKU_001",
            training_method="sequential",
            model=object(),
            validation_metrics={},
            test_metrics={},
            training_seconds=0.1,
            model_path=tmp_path / "missing.joblib",
        )


def test_invalid_tracking_uri_has_a_clear_error():
    with pytest.raises(RuntimeError, match="Could not configure MLflow"):
        setup_mlflow("unsupported://tracking-uri")


def test_sequential_training_logs_one_run_per_sku(tracking_uri, small_data, tmp_path):
    results = train_all_skus(
        small_data,
        model_directory=tmp_path / "sequential_models",
        results_path=tmp_path / "sequential_metrics.csv",
        log_to_mlflow=True,
        run_id="integration_run",
    )

    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    runs = MlflowClient(tracking_uri).search_runs([experiment.experiment_id])

    assert len(results) == 2
    assert len(runs) == 2
    assert {run.data.tags["pipeline_run_id"] for run in runs} == {"integration_run"}
    assert {run.data.tags["training_method"] for run in runs} == {"sequential"}
    assert {run.data.tags["sku_id"] for run in runs} == {"SKU_001", "SKU_002"}


def test_parallel_training_logs_runs_from_driver(tracking_uri, small_data, tmp_path):
    results = train_all_skus_parallel(
        small_data,
        cpu_budget=2,
        model_directory=tmp_path / "parallel_models",
        results_path=tmp_path / "parallel_metrics.csv",
        log_to_mlflow=True,
        run_id="integration_run",
    )

    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    runs = MlflowClient(tracking_uri).search_runs([experiment.experiment_id])

    assert len(results) == 2
    assert len(runs) == 2
    assert {run.data.tags["pipeline_run_id"] for run in runs} == {"integration_run"}
    assert {run.data.tags["training_method"] for run in runs} == {"parallel"}
    assert {run.data.tags["sku_id"] for run in runs} == {"SKU_001", "SKU_002"}



def test_undefined_metrics_are_tagged_and_run_id_is_logged(tracking_uri, small_data, tmp_path, trained_model):
    model = trained_model
    model_path = tmp_path / "model.joblib"
    joblib.dump(model, model_path)
    run_id = log_training_result("SKU_001", "sequential", model,
        {"mae": 2.0, "rmse": 3.0},
        {"mae": 2.0, "rmse": 3.0, "mape": float("nan"), "wape": float("nan")},
        0.1, model_path, pipeline_run_id="pipeline_test")
    run = MlflowClient(tracking_uri).get_run(run_id)
    assert run.data.tags["pipeline_run_id"] == "pipeline_test"
    for name in ("test_mape", "test_wape"):
        assert name not in run.data.metrics
        assert run.data.tags[f"{name}_status"] == "undefined"
    assert run.data.metrics["test_mae"] == 2.0



def log_example_model(model, data, model_path, **options):
    sku_id = data["sku_id"].iloc[0]
    arguments = {
        "sku_id": sku_id, "training_method": "sequential", "model": model,
        "validation_metrics": {"mae": 1.0, "rmse": 2.0},
        "test_metrics": {"mae": 1.0, "rmse": 3.0, "mape": 5.0, "wape": 4.0},
        "training_seconds": 0.1, "model_path": model_path,
        "input_example": get_features(data[data["split"] == "train"]).head(3),
        "comparison_tags": get_model_comparison_tags(data, FEATURE_COLUMNS),
        **options,
    }
    return log_training_result(**arguments)


def test_xgboost_packaging_signature_example_and_dependencies(
    tracking_uri, trained_model, small_data, model_artifact
):
    from mlflow.models import Model
    from mlflow import xgboost as mlflow_xgboost

    data = small_data[small_data["sku_id"] == "SKU_001"]
    run_id = log_example_model(trained_model, data, model_artifact, log_mlflow_model=True)
    run = MlflowClient(tracking_uri).get_run(run_id)
    uri = run.data.tags["mlflow_model_uri"]
    metadata = Model.load(uri)
    assert "xgboost" in metadata.flavors and "python_function" in metadata.flavors
    assert metadata.signature.inputs.input_names() == FEATURE_COLUMNS
    assert metadata.signature.outputs is not None
    assert metadata.saved_input_example_info is not None
    location = mlflow.artifacts.download_artifacts(artifact_uri=uri)
    from pathlib import Path
    dependencies = (Path(location) / "requirements.txt").read_text()
    assert "mlflow==3.17.2" in dependencies
    assert all(package + "==" in dependencies for package in ("xgboost", "numpy", "pandas", "scikit-learn", "scipy"))
    loaded = mlflow_xgboost.load_model(uri)
    example = get_features(data).head(3)
    np.testing.assert_allclose(loaded.predict(example), trained_model.predict(example))
    assert MlflowClient(tracking_uri).list_artifacts(run_id, "model")[0].path == "model/SKU_001.joblib"
    assert MlflowClient(tracking_uri).search_registered_models() == []


def test_per_sku_registration_versions_alias_and_reload(
    tracking_uri, trained_model, small_data, model_artifact
):
    from mlflow import xgboost as mlflow_xgboost
    client = MlflowClient(tracking_uri)
    data = small_data[small_data["sku_id"] == "SKU_001"]
    original_bytes = model_artifact.read_bytes()
    first = log_example_model(trained_model, data, model_artifact, register_model=True)
    first_run = client.get_run(first)
    assert first_run.data.tags["registered_model_name"] == "sku_sales_SKU_001"
    assert first_run.data.tags["registered_model_version"] == "1"
    assert first_run.data.tags["registered_model_uri"] == "models:/sku_sales_SKU_001/1"
    assert str(client.get_model_version_by_alias("sku_sales_SKU_001", "candidate").version) == "1"
    assert "champion" not in client.get_registered_model("sku_sales_SKU_001").aliases
    # An existing champion is preserved when the next result becomes candidate.
    client.set_registered_model_alias("sku_sales_SKU_001", "champion", "1")
    second = log_example_model(trained_model, data, model_artifact, register_model=True)
    assert client.get_run(second).data.tags["registered_model_version"] == "2"
    assert str(client.get_model_version_by_alias("sku_sales_SKU_001", "candidate").version) == "2"
    assert str(client.get_model_version_by_alias("sku_sales_SKU_001", "champion").version) == "1"
    loaded = mlflow_xgboost.load_model("models:/sku_sales_SKU_001@candidate")
    example = get_features(data).head(3)
    np.testing.assert_allclose(loaded.predict(example), trained_model.predict(example))
    other = small_data[small_data["sku_id"] == "SKU_002"]
    log_example_model(trained_model, other, model_artifact, register_model=True)
    assert str(client.get_model_version_by_alias("sku_sales_SKU_002", "candidate").version) == "1"
    assert model_artifact.read_bytes() == original_bytes


def test_disabled_model_logging_preserves_legacy_behavior(
    tracking_uri, trained_model, small_data, model_artifact, monkeypatch
):
    from mlflow import xgboost as mlflow_xgboost
    package = Mock(side_effect=AssertionError("Packaging must be opt-in"))
    register = Mock(side_effect=AssertionError("Registration must be opt-in"))
    monkeypatch.setattr(mlflow_xgboost, "log_model", package)
    monkeypatch.setattr(mlflow, "register_model", register)
    run_id = log_example_model(trained_model, small_data[small_data["sku_id"] == "SKU_001"], model_artifact)
    run = MlflowClient(tracking_uri).get_run(run_id)
    assert "registered_model_name" not in run.data.tags
    assert "mlflow_model_uri" not in run.data.tags
    assert run.data.metrics["validation_rmse"] == 2.0
    package.assert_not_called()
    register.assert_not_called()


@pytest.mark.parametrize("missing", ["input_example", "comparison_tags"])
def test_registration_requires_example_and_comparison_metadata(
    tracking_uri, trained_model, small_data, model_artifact, missing
):
    data = small_data[small_data["sku_id"] == "SKU_001"]
    with pytest.raises(ValueError):
        log_example_model(trained_model, data, model_artifact, register_model=True, **{missing: None})
    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    assert MlflowClient(tracking_uri).search_runs([experiment.experiment_id]) == []


def test_missing_metrics_are_undefined(tracking_uri, trained_model, small_data, model_artifact):
    run_id = log_example_model(trained_model, small_data[small_data["sku_id"] == "SKU_001"], model_artifact,
                               validation_metrics={}, test_metrics={})
    run = MlflowClient(tracking_uri).get_run(run_id)
    assert "validation_rmse" not in run.data.metrics
    assert run.data.tags["validation_rmse_status"] == "undefined"


def make_selection_run(run_id, tags, rmse, *, sku_id="SKU_001", status="FINISHED", test_rmse=1.0):
    return SimpleNamespace(
        info=SimpleNamespace(run_id=run_id, status=status),
        data=SimpleNamespace(tags={"sku_id": sku_id, **tags},
                             metrics={"validation_rmse": rmse, "test_rmse": test_rmse}),
    )


def test_selection_uses_validation_rmse_and_stable_ties(small_data):
    tags = get_model_comparison_tags(small_data[small_data["sku_id"] == "SKU_001"], FEATURE_COLUMNS)
    a = make_selection_run("a", tags, 2.0, test_rmse=100.0)
    b = make_selection_run("b", tags, 2.0, test_rmse=0.0)
    worse = make_selection_run("c", tags, 3.0, test_rmse=0.0)
    assert select_best_model([worse, b, a], "SKU_001", tags) is a
    assert select_best_model([a, b, worse], "SKU_001", tags) is a
    assert select_best_model([worse, b], "SKU_001", tags) is b


@pytest.mark.parametrize("metric", [None, float("nan"), float("inf"), -1.0, "invalid"])
def test_selection_skips_missing_or_undefined_rmse(small_data, metric):
    tags = get_model_comparison_tags(small_data[small_data["sku_id"] == "SKU_001"], FEATURE_COLUMNS)
    invalid = make_selection_run("invalid", tags, metric)
    assert select_best_model([invalid], "SKU_001", tags) is None
    invalid.data.metrics.pop("validation_rmse")
    assert select_best_model([invalid], "SKU_001", tags) is None


@pytest.mark.parametrize("difference", ["sku", "dataset_fingerprint", "feature_schema_fingerprint", "split_fingerprint", "missing_metadata", "failed", "undefined_status"])
def test_selection_rejects_incompatible_runs(small_data, difference):
    tags = get_model_comparison_tags(small_data[small_data["sku_id"] == "SKU_001"], FEATURE_COLUMNS)
    run = make_selection_run("a", tags, 0.0)
    if difference == "sku":
        run.data.tags["sku_id"] = "SKU_002"
    elif difference == "missing_metadata":
        run.data.tags.pop("dataset_fingerprint")
    elif difference == "failed":
        run.info.status = "FAILED"
    elif difference == "undefined_status":
        run.data.tags["validation_rmse_status"] = "undefined"
    else:
        run.data.tags[difference] = "different"
    assert select_best_model([run], "SKU_001", tags) is None


def test_selection_requires_comparison_metadata():
    for tags in ({}, None, {"dataset_fingerprint": "only_one"}):
        with pytest.raises(ValueError, match="fingerprints"):
            select_best_model([], "SKU_001", tags)


def test_comparison_fingerprints_detect_changes_without_mutating_data(small_data):
    data = small_data[small_data["sku_id"] == "SKU_001"].copy()
    original = data.copy(deep=True)
    tags = get_model_comparison_tags(data, FEATURE_COLUMNS)
    assert tags == get_model_comparison_tags(data.iloc[::-1], FEATURE_COLUMNS)
    pd.testing.assert_frame_equal(data, original)
    changed = data.copy()
    changed.loc[changed.index[0], "sales"] += 1
    assert tags["dataset_fingerprint"] != get_model_comparison_tags(changed, FEATURE_COLUMNS)["dataset_fingerprint"]
    changed = data.copy()
    changed.loc[changed.index[0], "split"] = "validation"
    assert tags["split_fingerprint"] != get_model_comparison_tags(changed, FEATURE_COLUMNS)["split_fingerprint"]
    changed = data.copy()
    changed["promotion"] = changed["promotion"].astype(float)
    assert tags["feature_schema_fingerprint"] != get_model_comparison_tags(changed, FEATURE_COLUMNS)["feature_schema_fingerprint"]
    with pytest.raises(ValueError, match="one SKU"):
        get_model_comparison_tags(small_data, FEATURE_COLUMNS)


def test_sequential_registration_flag_enables_tracking(tracking_uri, small_data, tmp_path, trained_model, monkeypatch):
    monkeypatch.setattr("src.train_model.train_sku_model", lambda *args: trained_model)
    results = train_all_skus(small_data[small_data["sku_id"] == "SKU_001"],
        model_directory=tmp_path / "models", results_path=tmp_path / "metrics.csv", register_model=True)
    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    runs = MlflowClient(tracking_uri).search_runs([experiment.experiment_id])
    assert len(results) == len(runs) == 1
    assert runs[0].data.tags["registered_model_name"] == "sku_sales_SKU_001"
    assert all(name in runs[0].data.tags for name in get_model_comparison_tags(small_data[small_data["sku_id"] == "SKU_001"], FEATURE_COLUMNS))



def test_parallel_registration_is_performed_by_driver(
    tracking_uri, small_data, tmp_path, trained_model, monkeypatch
):
    data = small_data[small_data["sku_id"] == "SKU_001"]
    from src.train_model import evaluate_model
    remote_results = {"SKU_001": {
        "model": trained_model,
        "validation_metrics": evaluate_model(trained_model, data[data["split"] == "validation"]),
        "test_metrics": evaluate_model(trained_model, data[data["split"] == "test"]),
        "training_seconds": 0.0, "ray_node_id": "local-test", "ray_node_ip": "127.0.0.1",
    }}
    monkeypatch.setattr("src.train_parallel.run_parallel_training", Mock(return_value=(remote_results, 0.0, 0.0)))
    train_all_skus_parallel(data, model_directory=tmp_path / "models",
                            results_path=tmp_path / "metrics.csv", register_model=True)
    client = MlflowClient(tracking_uri)
    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    runs = client.search_runs([experiment.experiment_id])
    assert len(runs) == 1
    assert runs[0].data.tags["training_method"] == "parallel"
    assert runs[0].data.tags["registered_model_name"] == "sku_sales_SKU_001"
    tags = get_model_comparison_tags(data, FEATURE_COLUMNS)
    assert select_best_model(runs, "SKU_001", tags).info.run_id == runs[0].info.run_id
    assert "champion" not in client.get_registered_model("sku_sales_SKU_001").aliases


def test_training_without_mlflow_keeps_tracking_disabled(small_data, tmp_path, trained_model, monkeypatch):
    data = small_data[small_data["sku_id"] == "SKU_001"]
    for module in ("src.train_model", "src.train_parallel"):
        monkeypatch.setattr(module + ".setup_mlflow", Mock(side_effect=AssertionError("MLflow disabled")))
        monkeypatch.setattr(module + ".log_training_result", Mock(side_effect=AssertionError("MLflow disabled")))
    monkeypatch.setattr("src.train_model.train_sku_model", lambda *args: trained_model)
    train_all_skus(data, model_directory=tmp_path / "models", results_path=tmp_path / "metrics.csv")


@pytest.mark.parametrize("script", ["train_model.py", "train_parallel.py"])
def test_cli_keeps_existing_flags_and_adds_opt_in_registry(script):
    from pathlib import Path
    import subprocess
    import sys
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, str(root / "src" / script), "--help"],
                            check=True, capture_output=True, text=True, timeout=30)
    assert all(flag in result.stdout for flag in ("--mlflow", "--run-id", "--register-model", "--log-mlflow-model"))



def test_registration_failure_preserves_joblib_and_marks_run_failed(
    tracking_uri, trained_model, small_data, model_artifact, monkeypatch
):
    original = model_artifact.read_bytes()
    monkeypatch.setattr(mlflow, "register_model", Mock(side_effect=RuntimeError("registry unavailable")))
    data = small_data[small_data["sku_id"] == "SKU_001"]
    with pytest.raises(RuntimeError, match="registry unavailable"):
        log_example_model(trained_model, data, model_artifact, register_model=True)
    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    runs = MlflowClient(tracking_uri).search_runs([experiment.experiment_id])
    assert len(runs) == 1 and runs[0].info.status == "FAILED"
    assert select_best_model(runs, "SKU_001", get_model_comparison_tags(data, FEATURE_COLUMNS)) is None
    assert model_artifact.read_bytes() == original
