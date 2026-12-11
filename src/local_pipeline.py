"""Run the six stages of the local XGBoost forecasting demo."""

import argparse
import json
import math
import os
from pathlib import Path
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from src.generate_data import generate_sales_data
from src.ingest_data import load_sales_data, validate_sales_data
from src.observability import STAGES, service_health, update_demo_status
from src.preprocess_data import preprocess_sales_data


ROOT = Path(__file__).resolve().parents[1]
DATA_FILES = ("generated_data.csv", "validated_data.csv", "preprocessed_data.csv",
              "train.csv", "validation.csv", "test.csv")
RESULT_FILES = ("predictions.csv", "sku_wise_results.csv", "model_metrics.csv",
                "training_summary.csv", "pipeline_health.csv", "airflow_task_status.csv",
                "ray_training_results.csv", "mlflow_runs.csv")
REGISTERED_MODEL = "sku_xgboost_forecaster"
EXPERIMENT = "local-xgboost-demand"


def save(frame, path):
    temporary = path.with_suffix(".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def train(data_dir, model_dir, result_dir, run_id, *, ray_driver=False):
    from src.train_model import get_features, get_model_path
    from src.train_parallel import run_parallel_training
    import joblib

    data = pd.read_csv(data_dir / "preprocessed_data.csv", parse_dates=["date"])
    budget = int(os.environ.get("MLOPS_CPU_BUDGET", "2"))
    if budget < 2:
        raise ValueError("The parallel demo requires at least two Ray CPUs")
    tasks, startup, duration = run_parallel_training(
        data, cpu_budget=budget, ray_address="auto" if ray_driver else os.environ.get("RAY_ADDRESS"),
        worker_nodes=ray_driver
    )
    if set(tasks) != set(data.sku_id) or len(tasks) != 100:
        raise RuntimeError("Ray did not return a trained model for all 100 SKUs")
    model_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    predictions = []
    for sku_id, holdout in data[data.split != "train"].groupby("sku_id"):
        result = tasks[sku_id]
        artifact = get_model_path(model_dir, sku_id)
        joblib.dump(result["model"], artifact)
        model = joblib.load(artifact)
        forecast = holdout[["sku_id", "date", "split", "sales"]].rename(columns={"sales": "actual_demand"})
        forecast["predicted_demand"] = model.predict(get_features(holdout))
        forecast["absolute_error"] = (forecast.actual_demand - forecast.predicted_demand).abs()
        forecast["run_id"] = run_id
        if not forecast.predicted_demand.map(math.isfinite).all():
            raise RuntimeError(f"{sku_id} produced invalid predictions")
        predictions.append(forecast)
        rows.append({
            "run_id": run_id, "sku_id": sku_id, "state": "success",
            "model_path": artifact.relative_to(ROOT).as_posix(),
            **{key: result[key] for key in ("training_seconds", "ray_node_id", "ray_node_ip",
                                           "ray_worker_id", "worker_pid", "started_at", "finished_at")},
            **{f"{split}_{metric}": value for split in ("validation", "test")
               for metric, value in result[f"{split}_metrics"].items()},
        })
    report = pd.DataFrame(rows)
    if ray_driver and report.ray_node_id.nunique() < 2:
        raise RuntimeError("Training did not reach two distinct Ray worker nodes")
    if report.ray_worker_id.nunique() < 2:
        raise RuntimeError("Ray did not use at least two workers")
    intervals = [(point, delta) for row in rows
                 for point, delta in ((row["started_at"], 1), (row["finished_at"], -1))]
    active = peak = 0
    for _, delta in sorted(intervals):
        active += delta
        peak = max(peak, active)
    if peak < 2:
        raise RuntimeError("Ray training did not overlap across workers")
    report["model"] = "xgboost"
    save(report, result_dir / "ray_training_results.csv")
    save(pd.concat(predictions, ignore_index=True), result_dir / "predictions.csv")
    save(pd.DataFrame([{"run_id": run_id, "trained_skus": len(report),
                        "unique_ray_workers": report.ray_worker_id.nunique(),
                        "peak_concurrent_tasks": peak, "ray_startup_seconds": startup,
                        "training_wall_seconds": duration}]), result_dir / "training_summary.csv")
    return {"trained_skus": len(report), "ray_workers": report.ray_worker_id.nunique(),
            "training_seconds": duration, "peak_concurrent_tasks": peak}


def submit_training_job(dashboard, run_id):
    """Run the driver on the Ray head, keeping Airflow off the Ray Client transport."""
    endpoint = dashboard.rstrip("/") + "/api/jobs/"
    prefix = f"xgboost-{run_id}-"

    def read(path=""):
        deadline = time.monotonic() + 120
        while True:
            try:
                with urlopen(endpoint + path, timeout=12) as response:
                    return json.load(response)
            except HTTPError as error:
                if error.code < 500 and error.code not in (408, 429):
                    raise
                if time.monotonic() >= deadline:
                    raise
            except OSError:
                if time.monotonic() >= deadline:
                    raise
            time.sleep(4)

    existing = [job["submission_id"] for job in read()
                if (job.get("submission_id") or "").startswith(prefix)
                and job["status"] not in ("FAILED", "STOPPED")]
    submission = max(existing) if existing else f"{prefix}{time.time_ns()}"
    if not existing:
        command = f"/opt/airflow/mlops-venv/bin/python -m src.local_pipeline ray_parallel_training --run-id {run_id} --ray-driver"
        payload = json.dumps({"submission_id": submission, "entrypoint": command,
                              "runtime_env": {"env_vars": {"MLOPS_CPU_BUDGET": os.getenv("MLOPS_CPU_BUDGET", "2")}}}).encode()
        try:
            with urlopen(Request(endpoint, data=payload, headers={"Content-Type": "application/json"}),
                         timeout=30) as response:
                json.load(response)
        except OSError as error:
            if isinstance(error, HTTPError) and error.code < 500:
                raise
            # A lost reply can occur after submission. Confirm before a DAG retry.
            read(submission)
    deadline = time.monotonic() + 90 * 60
    while time.monotonic() < deadline:
        job = read(submission)
        if job["status"] == "SUCCEEDED":
            result_dir = ROOT / "results" / run_id
            summary = pd.read_csv(result_dir / "training_summary.csv").iloc[0]
            return {"trained_skus": int(summary.trained_skus), "ray_workers": int(summary.unique_ray_workers),
                    "peak_concurrent_tasks": int(summary.peak_concurrent_tasks),
                    "training_seconds": float(summary.training_wall_seconds)}
        if job["status"] in ("FAILED", "STOPPED"):
            logs = read(f"{submission}/logs").get("logs", "")
            raise RuntimeError(f"Ray job {submission} {job['status']}: {job.get('message') or ''}\n{logs[-3000:]}")
        time.sleep(4)
    raise RuntimeError(f"Timed out following Ray job {submission}")


def track(data_dir, result_dir, run_id):
    import joblib
    import mlflow
    from mlflow import xgboost as mlflow_xgboost
    from src.mlflow_tracking import get_model_comparison_tags, log_training_result, setup_mlflow
    from src.train_model import FEATURE_COLUMNS, get_features

    experiment_id = setup_mlflow(experiment_name=EXPERIMENT)
    client = mlflow.MlflowClient()
    trained = pd.read_csv(result_dir / "ray_training_results.csv")
    eligible = trained[trained.validation_wape.map(math.isfinite) & (trained.validation_wape >= 0)]
    champion = eligible.sort_values(["validation_wape", "sku_id"]).iloc[0].sku_id
    data = pd.read_csv(data_dir / "preprocessed_data.csv", parse_dates=["date"])
    previous = {run.data.tags["sku_id"]: run for run in client.search_runs(
        [experiment_id], f"tags.pipeline_run_id = '{run_id}' AND attributes.status = 'FINISHED'"
    )}
    rows = []
    for row in trained.to_dict("records"):
        sku_id = row["sku_id"]
        sku = data[data.sku_id == sku_id]
        artifact = ROOT / row["model_path"]
        model = joblib.load(artifact)
        example = get_features(sku[sku.split == "validation"].head(5))
        previous_run = previous.get(sku_id)
        mlflow_id = previous_run.info.run_id if previous_run else log_training_result(
            sku_id, "ray", model,
            {metric: row[f"validation_{metric}"] for metric in ("mae", "rmse", "wape")},
            {metric: row[f"test_{metric}"] for metric in ("mae", "rmse", "wape", "mape")},
            row["training_seconds"], artifact, pipeline_run_id=run_id,
            log_mlflow_model=sku_id == champion, input_example=example,
            comparison_tags=get_model_comparison_tags(sku, FEATURE_COLUMNS),
        )
        run = client.get_run(mlflow_id)
        if run.info.status != "FINISHED" or not run.data.params or not client.list_artifacts(mlflow_id, "model"):
            raise RuntimeError(f"MLflow run {mlflow_id} is incomplete")
        version = ""
        if sku_id == champion:
            model_uri = run.data.tags["mlflow_model_uri"]
            existing = client.search_model_versions(f"name = '{REGISTERED_MODEL}'")
            registered = next((candidate for candidate in existing if candidate.run_id == mlflow_id), None)
            registered = registered or mlflow.register_model(model_uri, REGISTERED_MODEL)
            if registered.status != "READY":
                raise RuntimeError(f"Registered model is {registered.status}")
            loaded = mlflow_xgboost.load_model(f"models:/{REGISTERED_MODEL}/{registered.version}")
            np.testing.assert_allclose(loaded.predict(example), model.predict(example))
            version = registered.version
            client.set_registered_model_alias(REGISTERED_MODEL, "champion", version)
        rows.append({"run_id": run_id, "sku_id": sku_id, "mlflow_run_id": mlflow_id,
                     "status": run.info.status, "artifact_uri": run.info.artifact_uri,
                     "registered_version": version, **run.data.params, **run.data.metrics})
    save(pd.DataFrame(rows), result_dir / "mlflow_runs.csv")
    return {"mlflow_runs": len(rows), "champion_sku": champion}


def evaluate(result_dir):
    predictions = pd.read_csv(result_dir / "predictions.csv")
    rows = []
    for split, data in predictions.groupby("split"):
        error = data.actual_demand - data.predicted_demand
        nonzero = data.actual_demand.ne(0)
        rows.append({"model": "xgboost", "split": split, "rows": len(data),
                     "mae": error.abs().mean(), "rmse": (error.pow(2).mean()) ** .5,
                     "wape": 100 * error.abs().sum() / data.actual_demand.abs().sum(),
                     "mape": 100 * (error[nonzero].abs() / data.loc[nonzero, "actual_demand"].abs()).mean()})
    save(pd.DataFrame(rows), result_dir / "model_metrics.csv")
    save(pd.read_csv(result_dir / "ray_training_results.csv").drop(
        columns=["ray_node_id", "ray_node_ip", "ray_worker_id", "worker_pid", "started_at", "finished_at"]
    ), result_dir / "sku_wise_results.csv")
    health = service_health()
    save(pd.DataFrame(health), result_dir / "pipeline_health.csv")
    if not all(row["healthy"] for row in health):
        raise RuntimeError(f"Unhealthy services: {[row['service'] for row in health if not row['healthy']]}")


def run_stage(stage, run_id, airflow_run_id=""):
    from src.train_model import get_pipeline_run_id

    run_id = get_pipeline_run_id(run_id)
    data_dir = ROOT / "data" / "runs" / run_id
    result_dir = ROOT / "results" / run_id
    model_dir = ROOT / "models" / "parallel" / run_id
    data_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    update_demo_status(run_id, stage, "running", airflow_run_id=airflow_run_id)
    try:
        details = {}
        if stage == "generate_data":
            data = generate_sales_data(days=720)
            validate_sales_data(data, expected_days=720)
            if len(data) != 72_000 or data.sku_id.nunique() != 100:
                raise ValueError("Expected exactly 72,000 observations for 100 SKUs")
            save(data, data_dir / DATA_FILES[0])
            details = {"rows": len(data), "sku_count": data.sku_id.nunique()}
        elif stage == "validate_data":
            data = load_sales_data(data_dir / DATA_FILES[0])
            validate_sales_data(data, expected_days=720)
            save(data, data_dir / DATA_FILES[1])
            details = {"rows": len(data)}
        elif stage == "preprocess_data":
            data = preprocess_sales_data(data_dir / DATA_FILES[1], historical_days=720)
            save(data, data_dir / DATA_FILES[2])
            for split in ("train", "validation", "test"):
                save(data[data.split == split], data_dir / f"{split}.csv")
            details = {"rows": len(data)}
        elif stage == "ray_parallel_training":
            dashboard = os.environ.get("MLOPS_RAY_JOBS_URL")
            if dashboard:
                details = submit_training_job(dashboard, run_id)
            else:
                details = train(data_dir, model_dir, result_dir, run_id)
        elif stage == "mlflow_tracking":
            details = track(data_dir, result_dir, run_id)
        elif stage == "evaluate_and_save_results":
            evaluate(result_dir)
        else:
            raise ValueError(f"Unknown stage: {stage}")
    except Exception as error:
        update_demo_status(run_id, stage, "failed", airflow_run_id=airflow_run_id,
                           duration=time.monotonic() - start, error=str(error)[:500])
        raise
    update_demo_status(run_id, stage, "success", airflow_run_id=airflow_run_id,
                       duration=time.monotonic() - start, **details)
    print(f"{stage} succeeded for {run_id}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--airflow-run-id", default="")
    parser.add_argument("--ray-driver", action="store_true")
    args = parser.parse_args()
    if args.ray_driver:
        from src.train_model import get_pipeline_run_id

        run_id = get_pipeline_run_id(args.run_id)
        if args.stage != "ray_parallel_training":
            parser.error("--ray-driver is only valid for ray_parallel_training")
        train(ROOT / "data" / "runs" / run_id, ROOT / "models" / "parallel" / run_id,
              ROOT / "results" / run_id, run_id, ray_driver=True)
    else:
        run_stage(args.stage, args.run_id, args.airflow_run_id)


if __name__ == "__main__":
    main()

