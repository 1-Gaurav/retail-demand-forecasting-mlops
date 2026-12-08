from types import SimpleNamespace
from unittest.mock import Mock

from src import api


def test_completed_run_loads_matching_registry_version(monkeypatch):
    client = Mock()
    client.search_model_versions.return_value = [
        SimpleNamespace(version="2", run_id="newer"),
        SimpleNamespace(version="1", run_id="published"),
    ]
    client.get_run.side_effect = [
        SimpleNamespace(data=SimpleNamespace(tags={"pipeline_run_id": "incomplete"})),
        SimpleNamespace(data=SimpleNamespace(tags={"pipeline_run_id": "complete"})),
    ]
    load_model = Mock()
    monkeypatch.setattr(api, "_champion_model", None)
    monkeypatch.setattr(api.mlflow, "set_tracking_uri", Mock())
    monkeypatch.setattr(api.mlflow, "MlflowClient", lambda: client)
    monkeypatch.setattr(api, "load_model", load_model)

    assert api.get_champion_model("complete") is load_model.return_value
    assert api.get_champion_model("complete") is load_model.return_value
    load_model.assert_called_once_with("models:/sku_demand_forecaster/1")
