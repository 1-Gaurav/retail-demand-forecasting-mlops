"""Check the CSV progress and run isolation used by the local demo."""

from src import observability
from scripts import run_local_demo


def test_stage_status_csv_preserves_stages_and_isolates_runs(monkeypatch, tmp_path):
    monkeypatch.setattr(observability, "STATUS_DIRECTORY", tmp_path)
    observability.update_demo_status("first", "generate_data", "success", sku_count=100)
    observability.update_demo_status("first", "validate_data", "running")
    observability.update_demo_status("first", "validate_data", "failed", error="invalid, retry needed")
    first = observability.read_demo_status("first")["tasks"]
    assert first["generate_data"]["sku_count"] == "100"
    assert first["validate_data"]["state"] == "failed"
    assert first["validate_data"]["error"] == "invalid, retry needed"

    observability.update_demo_status("second", "generate_data", "running")
    assert set(observability.read_demo_status("second")["tasks"]) == {"generate_data"}
    assert observability.latest_pipeline_status()["run_id"] == "second"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["first.csv", "second.csv"]


def test_completed_pipeline_lookup_skips_newer_incomplete_runs(monkeypatch, tmp_path):
    monkeypatch.setattr(observability, "STATUS_DIRECTORY", tmp_path)
    for stage in observability.STAGES:
        observability.update_demo_status("completed", stage, "success")
    observability.update_task_status("new", "generate_data", "running")
    assert observability.latest_pipeline_status()["run_id"] == "new"
    assert observability.latest_pipeline_status(completed=True)["run_id"] == "completed"


def test_pipeline_monitor_recovers_after_airflow_timeout(monkeypatch):
    tasks = [{"task_id": task, "state": "success"} for task in sorted(run_local_demo.TASKS)]
    replies = iter([{"state": "running"}, TimeoutError("Airflow overloaded"),
                    {"state": "success"}, {"task_instances": tasks}])
    requests = []

    def request(service, path, **kwargs):
        requests.append((service, path, kwargs))
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(run_local_demo, "request", request)
    monkeypatch.setattr(run_local_demo.time, "sleep", lambda seconds: None)

    assert run_local_demo.follow_pipeline("auth", "existing-run") == (tasks, False)
    assert all("existing-run" in path and "method" not in kwargs for _, path, kwargs in requests)

