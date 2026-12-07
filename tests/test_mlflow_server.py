"""Opt-in HTTP integration checks for the isolated local Compose server."""

import hashlib
import json
import os
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen
from uuid import uuid4

import joblib
import mlflow
from mlflow import xgboost as mlflow_xgboost
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
import pytest
from xgboost import XGBRegressor

from src.mlflow_tracking import get_model_comparison_tags, log_training_result, setup_mlflow
from src.train_model import FEATURE_COLUMNS, get_features


@pytest.fixture
def local_server(monkeypatch):
    uri = os.environ.get("MLFLOW_SERVER_TEST_URI")
    state_file = os.environ.get("MLFLOW_SERVER_TEST_STATE")
    if not uri or not state_file:
        pytest.skip("Set MLFLOW_SERVER_TEST_URI and MLFLOW_SERVER_TEST_STATE for local HTTP checks")
    parsed = urlsplit(uri)
    if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("These integration checks only allow a local loopback HTTP server")
    previous_tracking_uri = mlflow.get_tracking_uri()
    previous_registry_uri = mlflow.get_registry_uri()
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("MLFLOW_REGISTRY_URI", uri)
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    try:
        with urlopen(uri.rstrip("/") + "/health", timeout=5) as response:
            assert response.status == 200
        with urlopen(uri.rstrip("/") + "/version", timeout=5) as response:
            assert response.read().decode().strip() == "3.17.2"
        yield uri, MlflowClient(tracking_uri=uri, registry_uri=uri), Path(state_file)
    finally:
        mlflow.end_run()
        mlflow.set_tracking_uri(previous_tracking_uri)
        mlflow.set_registry_uri(previous_registry_uri)


def test_server_logs_and_registers_existing_model(local_server, monkeypatch):
    uri, client, state_path = local_server
    if state_path.exists():
        raise FileExistsError("Use a new validation state file for each logging check")
    default_model = Path(__file__).resolve().parents[1] / "models" / "SKU_001.joblib"
    model_path = Path(os.environ.get("MLFLOW_SERVER_TEST_MODEL", str(default_model)))
    if not model_path.is_file():
        pytest.fail("Provide a trusted existing SKU_001 model using MLFLOW_SERVER_TEST_MODEL")

    def reject_training(*args, **kwargs):
        pytest.fail("Local server validation must reuse the existing model without training")

    monkeypatch.setattr(XGBRegressor, "fit", reject_training)
    model_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
    model = joblib.load(model_path)
    data = pd.DataFrame({
        "date": pd.date_range("2025-01-01", periods=3),
        "sku_id": ["SKU_001"] * 3,
        "sales": [1, 2, 3],
        "split": ["train", "validation", "test"],
        **{name: [1.0, 2.0, 3.0] for name in FEATURE_COLUMNS},
    })
    example = get_features(data)
    experiment_name = "compose_validation_" + uuid4().hex
    setup_mlflow(uri, experiment_name=experiment_name)
    run_id = log_training_result(
        sku_id="SKU_001", training_method="local_server_validation", model=model,
        validation_metrics={"mae": 1.0, "rmse": 2.0},
        test_metrics={"mae": 1.0, "rmse": 3.0, "mape": 4.0, "wape": 5.0},
        training_seconds=0.0, model_path=model_path,
        pipeline_run_id="validation_" + uuid4().hex,
        register_model=True, input_example=example,
        comparison_tags=get_model_comparison_tags(data, FEATURE_COLUMNS),
    )
    client.set_tag(run_id, "validation_only", "true")
    run = client.get_run(run_id)
    experiment = client.get_experiment(run.info.experiment_id)
    assert experiment.name == experiment_name
    assert run.info.status == "FINISHED"
    assert run.info.artifact_uri.startswith("mlflow-artifacts:/")
    assert run.data.params["n_estimators"] == str(model.get_params()["n_estimators"])
    assert run.data.metrics["validation_rmse"] == 2.0
    model_name = run.data.tags["registered_model_name"]
    model_version = run.data.tags["registered_model_version"]
    assert client.get_model_version(model_name, model_version).status == "READY"
    assert str(client.get_model_version_by_alias(model_name, "candidate").version) == model_version
    assert "champion" not in client.get_registered_model(model_name).aliases
    loaded = mlflow_xgboost.load_model(run.data.tags["registered_model_uri"])
    predictions = model.predict(example)
    np.testing.assert_array_equal(loaded.predict(example), predictions)
    alias_uri = f"models:/{model_name}@candidate"
    np.testing.assert_array_equal(mlflow_xgboost.load_model(alias_uri).predict(example), predictions)
    assert hashlib.sha256(model_path.read_bytes()).hexdigest() == model_hash
    state = {
        "run_id": run_id,
        "experiment_id": run.info.experiment_id,
        "experiment_name": experiment_name,
        "model_name": model_name,
        "model_version": model_version,
        "model_uri": run.data.tags["registered_model_uri"],
        "alias_uri": alias_uri,
        "parameters": run.data.params,
        "metrics": run.data.metrics,
        "version_count": len(client.search_model_versions(f"name = '{model_name}'")),
        "input_example": example.to_dict(orient="list"),
        "predictions": predictions.tolist(),
        "raw_artifact": "model/" + model_path.name,
        "raw_artifact_sha256": model_hash,
    }
    with state_path.open("x") as output:
        json.dump(state, output, indent=2)


def test_server_preserves_runs_models_and_artifacts(local_server, tmp_path):
    _, client, state_path = local_server
    if not state_path.is_file():
        pytest.fail("Run the logging check once before checking persistence")
    state = json.loads(state_path.read_text())
    run = client.get_run(state["run_id"])
    assert run.info.status == "FINISHED"
    assert run.info.experiment_id == state["experiment_id"]
    assert client.get_experiment(state["experiment_id"]).name == state["experiment_name"]
    assert run.data.params == state["parameters"]
    assert run.data.metrics == state["metrics"]
    assert client.get_model_version(state["model_name"], state["model_version"]).status == "READY"
    assert str(client.get_model_version_by_alias(state["model_name"], "candidate").version) == state["model_version"]
    assert len(client.search_model_versions(f"name = '{state['model_name']}'")) == state["version_count"]
    loaded = mlflow_xgboost.load_model(state["model_uri"])
    example = pd.DataFrame(state["input_example"])
    np.testing.assert_array_equal(loaded.predict(example), state["predictions"])
    loaded_alias = mlflow_xgboost.load_model(state["alias_uri"])
    np.testing.assert_array_equal(loaded_alias.predict(example), state["predictions"])
    artifact = client.download_artifacts(state["run_id"], state["raw_artifact"], str(tmp_path))
    assert hashlib.sha256(Path(artifact).read_bytes()).hexdigest() == state["raw_artifact_sha256"]
