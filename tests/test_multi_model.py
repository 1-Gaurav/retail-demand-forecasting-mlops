import numpy as np
import pandas as pd
import pytest
from xgboost import XGBRegressor
from src.multi_model import _forecast_one, _score


def test_percentage_metrics_handle_zero_actuals():
    metrics = _score([0, 10], [5, 8])
    assert metrics["mae"] == 3.5
    assert metrics["mape"] == 20
    assert metrics["wape"] == 70
    assert _score([0, 0], [1, 1])["wape"] is None
    assert _score([0, 0], [1, 1])["r2"] is None


def test_recursive_xgboost_does_not_read_observed_holdout_demand(tmp_path):
    data = pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=50),
        "sales": np.arange(50) % 7 + 1,
        "price": [10.0] * 50,
        "promotion": np.arange(50) % 2,
    })
    original = _forecast_one("xgboost", "SKU_001", data, tmp_path, 30, 40)
    data.loc[30:, "sales"] += 1000
    changed = _forecast_one("xgboost", "SKU_001", data, tmp_path, 30, 40)
    assert [item["predicted"] for item in original["predictions"]] == [
        item["predicted"] for item in changed["predictions"]
    ]
    assert [item["split"] for item in changed["predictions"]] == ["validation"] * 10 + ["test"] * 10
    artifact = tmp_path / "xgboost" / "models" / "SKU_001.json"
    restored = XGBRegressor()
    restored.load_model(artifact)
    assert artifact.stat().st_size > 0
    assert restored.get_booster().num_boosted_rounds() == 100
    assert list(artifact.parent.iterdir()) == [artifact]

@pytest.mark.parametrize("resume", [False, True])
def test_ray_job_uses_the_existing_worker_environment(monkeypatch, tmp_path, resume):
    import sys
    from types import ModuleType, SimpleNamespace

    from requests.exceptions import ConnectionError
    from src import multi_model

    class Client:
        status_attempts = 0

        def list_jobs(self):
            return [SimpleNamespace(submission_id="sku-forecast-test_run-123", status="RUNNING")] if resume else []

        def __init__(self, url):
            assert url == "http://ray:8265"

        def submit_job(self, **options):
            assert not resume, "A running job must be reused"
            assert "runtime_env" not in options
            assert "env MLFLOW_TRACKING_URI=http://mlflow:5000" in options["entrypoint"]

        def get_job_info(self, submission_id):
            self.status_attempts += 1
            if self.status_attempts == 1:
                raise ConnectionError("Temporary DNS failure")
            return SimpleNamespace(status=job_submission.JobStatus.FAILED, message="Worker did not register")

        def get_job_logs(self, submission_id):
            return ""

        def stop_job(self, submission_id):
            pytest.fail('A status read failure must not stop the Ray job')

    monkeypatch.setattr(multi_model.time, 'sleep', lambda _: None)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    ray = ModuleType("ray")
    job_submission = ModuleType("ray.job_submission")
    job_submission.JobStatus = SimpleNamespace(FAILED="FAILED", SUCCEEDED="SUCCEEDED", STOPPED="STOPPED")
    job_submission.JobSubmissionClient = Client
    monkeypatch.setitem(sys.modules, "ray", ray)
    monkeypatch.setitem(sys.modules, "ray.job_submission", job_submission)
    with pytest.raises(RuntimeError, match="Worker did not register"):
        multi_model.submit_training_job(tmp_path / "data.csv", "test_run", "http://ray:8265")
