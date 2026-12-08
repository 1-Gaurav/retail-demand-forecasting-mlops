"""Check the CSV progress and run isolation used by the local demo."""

from src import observability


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

