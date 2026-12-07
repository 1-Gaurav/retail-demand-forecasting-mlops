"""Verify the exact Airflow run and publish its demo outputs."""

import argparse
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

from src.local_pipeline import DATA_FILES, RESULT_FILES, ROOT, save
from src.observability import STAGES, service_health


DAG_ID = "sku_forecasting_pipeline"


def airflow_tasks(airflow_run_id):
    output = subprocess.check_output(
        ["airflow", "tasks", "states-for-dag-run", DAG_ID, airflow_run_id, "--output", "json"],
        text=True,
    )
    tasks = pd.DataFrame(json.loads(output))
    if set(tasks.task_id) != set(STAGES) or len(tasks) != len(STAGES) or not tasks.state.eq("success").all():
        raise RuntimeError(f"Airflow did not report six successful tasks: {tasks.to_dict('records')}")
    tasks["airflow_run_id"] = airflow_run_id
    return tasks.set_index("task_id").loc[list(STAGES)].reset_index()


def verify_outputs(data_dir, result_dir, model_dir):
    row_counts = (72_000, 72_000, 72_000, 50_400, 10_800, 10_800)
    frames = {}
    for name, count in zip(DATA_FILES, row_counts):
        frame = pd.read_csv(data_dir / name, parse_dates=["date"])
        if len(frame) != count or frame.duplicated(["sku_id", "date"]).any():
            raise RuntimeError(f"Unexpected row count or duplicate SKU/date in {name}")
        if frame.sku_id.nunique() != 100 or not frame.groupby("sku_id").size().eq(count // 100).all():
            raise RuntimeError(f"Unexpected SKU coverage in {name}")
        frames[name] = frame
    processed = frames["preprocessed_data.csv"]
    for split in ("train", "validation", "test"):
        pd.testing.assert_frame_equal(
            frames[f"{split}.csv"], processed[processed.split == split].reset_index(drop=True)
        )
    predictions = pd.read_csv(result_dir / "predictions.csv", parse_dates=["date"])
    holdout = processed[processed.split != "train"][["sku_id", "date", "split", "sales"]]
    actuals = predictions[["sku_id", "date", "split", "actual_demand"]].rename(columns={"actual_demand": "sales"})
    keys = ["sku_id", "date"]
    pd.testing.assert_frame_equal(actuals.sort_values(keys).reset_index(drop=True),
                                  holdout.sort_values(keys).reset_index(drop=True))
    if not predictions.predicted_demand.map(math.isfinite).all():
        raise RuntimeError("Predictions contain nonfinite values")
    example = holdout[holdout.split == "test"].iloc[0]
    sku = processed[processed.sku_id == example.sku_id].sort_values("date")
    features = sku[sku.date == example.date].iloc[0]
    request = Request("http://api:8000/predict", headers={"Content-Type": "application/json"},
                      data=json.dumps({"sku_id": example.sku_id, "price": float(features.price),
                                       "promotion": int(features.promotion),
                                       "forecast_date": example.date.date().isoformat(),
                                       "history": sku[sku.date < example.date].sales.tail(14).tolist()}).encode())
    with urlopen(request, timeout=15) as response:
        forecast = json.load(response)
    expected = predictions.loc[(predictions.sku_id == example.sku_id)
                               & (predictions.date == example.date), "predicted_demand"].item()
    if forecast["sku_id"] != example.sku_id or not math.isclose(
        forecast["predicted_sales"], max(0, expected), rel_tol=1e-6
    ):
        raise RuntimeError("FastAPI prediction does not match the saved SKU forecast")
    ray = pd.read_csv(result_dir / "ray_training_results.csv")
    runs = pd.read_csv(result_dir / "mlflow_runs.csv")
    sku_ids = set(processed.sku_id)
    if (len(ray) != 100 or set(ray.sku_id) != sku_ids or not ray.state.eq("success").all()
            or ray.ray_worker_id.nunique() < 2 or {p.stem for p in model_dir.glob("*.joblib")} != sku_ids):
        raise RuntimeError("Ray results or saved model artifacts do not cover all SKUs")
    if (len(runs) != 100 or set(runs.sku_id) != sku_ids or runs.mlflow_run_id.nunique() != 100
            or not runs.status.eq("FINISHED").all() or runs.registered_version.notna().sum() != 1):
        raise RuntimeError("MLflow runs or registered model coverage is invalid")
    return row_counts


def verify_prometheus(run_id):
    query = f'mlops_pipeline_healthy * on() mlops_pipeline_run_info{{run_id="{run_id}"}}'
    url = "http://prometheus:9090/api/v1/query?" + urlencode({"query": query})
    for _ in range(15):
        with urlopen(url, timeout=5) as response:
            samples = json.load(response)["data"]["result"]
        if any(float(sample["value"][1]) == 1 for sample in samples):
            return
        time.sleep(2)
    raise RuntimeError("Prometheus has no healthy sample for this pipeline run")


def publish(source, target):
    temporary = target.with_suffix(".publish.tmp")
    shutil.copyfile(source, temporary)
    temporary.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("airflow_run_id")
    args = parser.parse_args()
    airflow_run_id = args.airflow_run_id
    run_id = "airflow_" + hashlib.sha256(f"{DAG_ID}:{airflow_run_id}".encode()).hexdigest()[:32]
    data_dir = ROOT / "data" / "runs" / run_id
    result_dir = ROOT / "results" / run_id
    model_dir = ROOT / "models" / "parallel" / run_id
    tasks = airflow_tasks(airflow_run_id)
    row_counts = verify_outputs(data_dir, result_dir, model_dir)
    verify_prometheus(run_id)
    health = pd.DataFrame(service_health())
    if not health.healthy.all():
        raise RuntimeError(f"Service health changed after the DAG completed: {health.to_dict('records')}")
    save(tasks, result_dir / "airflow_task_status.csv")
    save(health, result_dir / "pipeline_health.csv")
    summary_path = result_dir / "training_summary.csv"
    summary = pd.read_csv(summary_path)
    elapsed = (pd.to_datetime(tasks.end_date, utc=True).max()
               - pd.to_datetime(tasks.start_date, utc=True).min()).total_seconds()
    if not math.isfinite(elapsed) or elapsed <= 0:
        raise RuntimeError("Airflow did not report valid task timestamps")
    summary["pipeline_seconds"] = elapsed
    save(summary, summary_path)
    record = summary.iloc[0]
    metrics = pd.read_csv(result_dir / "model_metrics.csv")
    runs = pd.read_csv(result_dir / "mlflow_runs.csv")
    champion = runs.loc[runs.registered_version.notna()].iloc[0]
    lines = [
        "SKU demand forecasting | Successful local execution",
        f"Airflow DAG run: {airflow_run_id}",
        f"Pipeline artifact ID: {run_id}",
        f"Verified at: {datetime.now().astimezone().isoformat()}",
        f"Airflow execution: {elapsed:.2f} s from first task start through last task end",
        "Airflow tasks: " + ", ".join(f"{row.task_id}={row.state}" for row in tasks.itertuples()),
        "Synthetic daily history: 100 SKUs x 720 days = 72,000 rows",
        f"Successfully trained SKUs: {int(record.trained_skus)}",
        f"Ray task wall time: {record.training_wall_seconds:.2f} s",
        f"Ray workers used: {int(record.unique_ray_workers)}",
        f"Peak simultaneous training tasks: {int(record.peak_concurrent_tasks)}",
        f"Finished MLflow runs: {len(runs)}",
        f"Registered champion: {champion.sku_id}, version {champion.registered_version:.0f}",
        "Selection criterion: lowest finite validation WAPE across eligible SKU models",
        "Forecast evaluation: rolling one-day-ahead using observed prior demand",
    ]
    for row in metrics.itertuples():
        lines.append(f"{row.split.title()} ({row.rows} rows): MAE={row.mae:.4f}, RMSE={row.rmse:.4f}, "
                     f"MAPE={row.mape:.2f}%, WAPE={row.wape:.2f}%")
    lines.extend(f"{row.service}: healthy (HTTP {row.http_status})" for row in health.itertuples())
    lines.append("Output locations relative to the project root:")
    for name, count in zip(DATA_FILES, row_counts):
        lines.append(f"  data/{name} ({count:,} rows)")
        publish(data_dir / name, ROOT / "data" / name)
    for name in RESULT_FILES:
        lines.append(f"  results/{name}")
        publish(result_dir / name, ROOT / "results" / name)
    lines.extend(["  results/result.txt", f"  models/parallel/{run_id}/", ""])
    report = result_dir / "result.txt"
    report.write_text("\n".join(lines), encoding="utf-8")
    publish(report, ROOT / "results" / "result.txt")
    print(report.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()

