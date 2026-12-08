"""Persist real pipeline progress for the local API and Prometheus scraper."""

import csv
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import tempfile
from datetime import datetime, timezone
from urllib.request import urlopen


PROJECT_ROOT = Path(__file__).resolve().parents[1]
STATUS_DIRECTORY = PROJECT_ROOT / "results" / "pipeline_status"


def status_path(run_id):
    return STATUS_DIRECTORY / f"{run_id}.json"


def update_task_status(run_id, task_id, state, **details):
    """Atomically record an Airflow or local stage state without losing prior stages."""
    STATUS_DIRECTORY.mkdir(parents=True, exist_ok=True)
    path = status_path(run_id)
    status = {"run_id": run_id, "tasks": {}}
    if path.exists():
        status = json.loads(path.read_text(encoding="utf-8"))
    status["tasks"][task_id] = {
        "state": state,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        **details,
    }
    status["updated_at"] = datetime.now(timezone.utc).isoformat()
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=STATUS_DIRECTORY,
        prefix=f".{run_id}.", suffix=".tmp", delete=False,
    ) as temporary:
        json.dump(status, temporary, indent=2)
        temporary_path = Path(temporary.name)
    temporary_path.replace(path)
    return status


def latest_pipeline_status(*, completed=False):
    """Return the latest run, optionally requiring every stage to succeed."""
    if not STATUS_DIRECTORY.is_dir():
        return None
    candidates = list(STATUS_DIRECTORY.glob("*.csv")) + list(STATUS_DIRECTORY.glob("*.json"))
    for path in sorted(candidates, key=lambda item: item.stat().st_mtime, reverse=True):
        status = read_demo_status(path.stem) if path.suffix == ".csv" else json.loads(path.read_text(encoding="utf-8"))
        if not completed or all(status["tasks"].get(stage, {}).get("state") == "success" for stage in STAGES):
            return status
    return None


STAGES = ("generate_data", "validate_data", "preprocess_data", "ray_parallel_training",
          "mlflow_tracking", "evaluate_and_save_results")
SERVICE_URLS = {
    "airflow": "http://airflow:8080/api/v2/monitor/health",
    "ray": "http://ray:8265/api/version",
    "mlflow": "http://mlflow:5000/health",
    "api": "http://api:8000/health",
    "prometheus": "http://prometheus:9090/-/ready",
    "grafana": "http://grafana:3000/api/health",
}


def probe_service(service, url):
    checked_at = datetime.now(timezone.utc).isoformat()
    try:
        with urlopen(url, timeout=2) as response:
            healthy = response.status == 200
            if service == "airflow":
                payload = json.load(response)
                healthy = healthy and all(
                    payload.get(key, {}).get("status") == "healthy"
                    for key in ("metadatabase", "scheduler", "dag_processor", "triggerer")
                )
            return {"service": service, "healthy": healthy, "http_status": response.status,
                    "checked_at": checked_at}
    except (OSError, ValueError):
        return {"service": service, "healthy": False, "http_status": "", "checked_at": checked_at}


def service_health():
    with ThreadPoolExecutor(max_workers=len(SERVICE_URLS)) as executor:
        return list(executor.map(probe_service, SERVICE_URLS, SERVICE_URLS.values()))


def read_demo_status(run_id):
    with (STATUS_DIRECTORY / f"{run_id}.csv").open(encoding="utf-8", newline="") as stream:
        return {"run_id": run_id, "tasks": {row["task_id"]: row for row in csv.DictReader(stream)}}


def update_demo_status(run_id, task_id, state, **details):
    STATUS_DIRECTORY.mkdir(parents=True, exist_ok=True)
    path = STATUS_DIRECTORY / f"{run_id}.csv"
    tasks = read_demo_status(run_id)["tasks"] if path.exists() else {}
    tasks[task_id] = {"task_id": task_id, "state": state,
                      "updated_at": datetime.now(timezone.utc).isoformat(), **details}
    fields = list(dict.fromkeys(field for row in tasks.values() for field in row))
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=STATUS_DIRECTORY,
                                     suffix=".tmp", delete=False) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(tasks.values())
        temporary = Path(stream.name)
    temporary.replace(path)
