"""Recovery selection checks without touching Airflow or executing tasks."""

from unittest.mock import Mock

import pytest

from scripts import recover_airflow_verification as recovery


def preview():
    return {"total_entries": 1, "task_instances": [{
        "id": recovery.TASK_INSTANCE_ID, "dag_id": recovery.DAG_ID,
        "dag_run_id": recovery.RUN_ID, "task_id": recovery.TASK_ID,
        "map_index": -1, "state": "failed", "try_number": 1,
    }]}


@pytest.mark.parametrize("apply", [False, True])
def test_recovery_previews_before_optional_exact_clear(monkeypatch, apply):
    request = Mock(side_effect=[{"access_token": "test-token"}, preview(), preview()])
    monkeypatch.setattr(recovery, "request_json", request)
    monkeypatch.setenv("AIRFLOW_ADMIN_USERNAME", "test-user")
    monkeypatch.setenv("AIRFLOW_ADMIN_PASSWORD", "test-password")
    recovery.recover_verification(apply=apply)
    assert request.call_count == (3 if apply else 2)
    body = request.call_args_list[1].args[1]
    assert body == {
        "dry_run": True, "dag_run_id": recovery.RUN_ID,
        "task_ids": [["verify_results", -1]], "only_failed": True,
        "reset_dag_runs": True, "include_upstream": False,
        "include_downstream": False, "include_past": False,
        "include_future": False, "run_on_latest_version": True,
    }
    if apply:
        assert request.call_args_list[2].args[1] == {**body, "dry_run": False}


@pytest.mark.parametrize("field,value", [
    ("id", "different-instance"), ("task_id", "train_models"),
    ("dag_run_id", "another-run"), ("state", "success"), ("map_index", 0),
])
def test_unexpected_target_cannot_be_cleared(monkeypatch, field, value):
    result = preview()
    result["task_instances"][0][field] = value
    request = Mock(side_effect=[{"access_token": "test-token"}, result])
    monkeypatch.setattr(recovery, "request_json", request)
    monkeypatch.setenv("AIRFLOW_ADMIN_USERNAME", "test-user")
    monkeypatch.setenv("AIRFLOW_ADMIN_PASSWORD", "test-password")
    with pytest.raises(ValueError):
        recovery.recover_verification(apply=True)
    assert request.call_count == 2


@pytest.mark.parametrize("count", [0, 2])
def test_empty_or_multiple_targets_rejected(count):
    result = preview()
    result["total_entries"] = count
    result["task_instances"] *= count
    with pytest.raises(ValueError):
        recovery.validate_preview(result)
