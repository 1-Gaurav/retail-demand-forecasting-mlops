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



def test_ray_job_monitor_reattaches_without_resubmission(monkeypatch, tmp_path):
    import io
    import json

    from src import local_pipeline

    run_id = "airflow_existing"
    result_dir = tmp_path / "results" / run_id
    result_dir.mkdir(parents=True)
    (result_dir / "training_summary.csv").write_text(
        "trained_skus,unique_ray_workers,peak_concurrent_tasks,training_wall_seconds\\n100,2,2,3.5\\n"
        .replace("\\n", "\n"), encoding="utf-8",
    )
    submission = "xgboost-airflow_existing-1"
    replies = iter([TimeoutError("DNS probe failed"),
                    [{"submission_id": submission, "status": "RUNNING"}],
                    {"status": "SUCCEEDED"}])
    requests = []

    def open_request(url, timeout):
        requests.append(url)
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return io.BytesIO(json.dumps(reply).encode())

    monkeypatch.setattr(local_pipeline, "ROOT", tmp_path)
    monkeypatch.setattr(local_pipeline, "urlopen", open_request)
    monkeypatch.setattr(local_pipeline.time, "sleep", lambda seconds: None)

    assert local_pipeline.submit_training_job("http://ray:8265", run_id) == {
        "trained_skus": 100, "ray_workers": 2, "peak_concurrent_tasks": 2, "training_seconds": 3.5,
    }
    assert requests == ["http://ray:8265/api/jobs/"] * 2 + [f"http://ray:8265/api/jobs/{submission}"]
