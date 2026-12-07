"""Preview, or explicitly clear, only the first run's failed verification task."""

import argparse
import json
import os
import sys
import urllib.request


DAG_ID = "sku_forecasting_pipeline"
RUN_ID = "manual__first_controlled_20261029"
TASK_ID = "verify_results"
TASK_INSTANCE_ID = "01a188e6-b02c-76a7-a0b4-5d951a3fb8c5"
API_URL = "http://airflow-api:8080"


def request_json(path, body, token=None):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = "Bearer " + token
    request = urllib.request.Request(
        API_URL + path, data=json.dumps(body).encode(), headers=headers,
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=30) as response:
        return json.load(response)


def validate_preview(preview):
    tasks = preview.get("task_instances", [])
    if preview.get("total_entries") != 1 or len(tasks) != 1:
        raise ValueError("Expected exactly one failed verification task")
    task = tasks[0]
    expected = {
        "id": TASK_INSTANCE_ID, "dag_id": DAG_ID, "dag_run_id": RUN_ID,
        "task_id": TASK_ID, "map_index": -1, "state": "failed",
    }
    if any(task.get(key) != value for key, value in expected.items()):
        raise ValueError("The preview does not match the approved task instance")
    return {**expected, "try_number": task["try_number"]}


def recover_verification(apply=False):
    token = request_json("/auth/token", {
        "username": os.environ["AIRFLOW_ADMIN_USERNAME"],
        "password": os.environ["AIRFLOW_ADMIN_PASSWORD"],
    })["access_token"]
    body = {
        "dry_run": True, "dag_run_id": RUN_ID, "task_ids": [[TASK_ID, -1]],
        "only_failed": True, "reset_dag_runs": True,
        "include_upstream": False, "include_downstream": False,
        "include_past": False, "include_future": False,
        "run_on_latest_version": True,
    }
    path = f"/api/v2/dags/{DAG_ID}/clearTaskInstances"
    target = validate_preview(request_json(path, body, token))
    print(json.dumps({"dry_run": True, "target": target}), flush=True)
    if apply:
        request_json(path, {**body, "dry_run": False}, token)
        print("Cleared only the validated verification instance; existing run queued")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Clear the validated task; default is preview only")
    arguments = parser.parse_args()
    try:
        recover_verification(apply=arguments.apply)
    except Exception as error:
        print(f"Recovery stopped ({type(error).__name__}); details suppressed to protect credentials", file=sys.stderr)
        sys.exit(1)
