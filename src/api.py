"""FastAPI predictions, health checks, and live Prometheus metrics."""

import joblib
from functools import lru_cache
import os
from datetime import date
from pathlib import Path


import mlflow
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from mlflow.pyfunc import load_model
from pydantic import BaseModel, Field
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Gauge, generate_latest
from starlette.responses import Response

from src.observability import STAGES, latest_pipeline_status, service_health
from src.train_model import get_features


PROJECT_ROOT = Path(__file__).resolve().parents[1]



@lru_cache(maxsize=8)
def legacy_xgboost_model(path):
    from xgboost import Booster

    return Booster(params={"nthread": 1}, model_file=str(path))


app = FastAPI(title="SKU Demand Forecast API", version="1.0.0")


class PredictionRequest(BaseModel):
    sku_id: str = Field(pattern=r"^SKU_\d{3}$")
    price: float = Field(gt=0)
    promotion: int = Field(ge=0, le=1)
    forecast_date: date = Field(default_factory=date.today)
    history: list[float] | None = Field(default=None, min_length=14, max_length=14)
    day_of_week: int = Field(default=0, ge=0, le=6)
    month: int = Field(default=1, ge=1, le=12)
    day_of_month: int = Field(default=1, ge=1, le=31)
    lag_1: float = Field(default=0, ge=0)
    lag_7: float = Field(default=0, ge=0)
    lag_14: float = Field(default=0, ge=0)
    rolling_mean_7: float = Field(default=0, ge=0)
    rolling_mean_14: float = Field(default=0, ge=0)


_champion_model = None


def get_champion_model(run_id=None):
    """Reload the registered model when the completed pipeline changes."""
    global _champion_model
    cached = _champion_model
    if cached is None or cached[0] != run_id:
        mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow:5000"))
        name = "sku_demand_forecaster"
        uri = f"models:/{name}@champion"
        if run_id:
            client = mlflow.MlflowClient()
            versions = client.search_model_versions(f"name = '{name}'")
            version = next((item.version for item in versions if item.run_id and
                            client.get_run(item.run_id).data.tags.get("pipeline_run_id") == run_id), None)
            if version is None:
                raise HTTPException(503, "The completed pipeline has no registered champion")
            uri = f"models:/{name}/{version}"
        cached = (run_id, load_model(uri))
        _champion_model = cached
    return cached[1]


@app.get("/health")
def health():
    status = latest_pipeline_status()
    return {"status": "ok", "pipeline_run_id": status.get("run_id") if status else None}


@app.post("/predict")
def predict(request: PredictionRequest):
    history = request.history or [request.lag_14] * 7 + [request.lag_7] * 6 + [request.lag_1]
    if not np.isfinite(np.asarray(history + [request.price], dtype=float)).all():
        raise HTTPException(status_code=422, detail="Features must be finite numbers")
    row = pd.DataFrame([{"sku_id": request.sku_id, "history": history, "date": pd.Timestamp(request.forecast_date), "price": request.price, "promotion": request.promotion}])
    try:
        status = latest_pipeline_status()
        if status and status["tasks"].get("evaluate_and_save_results", {}).get("state") != "success":
            status = latest_pipeline_status(completed=True) or status
        training = status["tasks"].get("ray_parallel_training", {}) if status else {}
        if training.get("completed_tasks") in (300, "300"):
            if status["tasks"].get("evaluate_and_save_results", {}).get("state") != "success":
                raise HTTPException(status_code=503, detail="The three-model champion is being evaluated")
            artifact = PROJECT_ROOT / "results" / status["run_id"] / "xgboost" / "models" / f"{request.sku_id}.json"
            if artifact.is_file():
                day = request.forecast_date
                features = np.asarray([[day.weekday(), day.month, request.price, request.promotion,
                                        history[-1], history[-7], history[-14],
                                        np.mean(history[-7:]), np.mean(history)]], dtype=np.float32)
                estimate = float(legacy_xgboost_model(artifact).inplace_predict(features)[0])
                model_name = "SKU XGBoost"
            else:
                estimate = float(get_champion_model(status["run_id"]).predict(row)[0])
                model_name = "registered champion"
        elif training:
            artifact = PROJECT_ROOT / "models" / "parallel" / status["run_id"] / f"{request.sku_id}.joblib"
            if status["tasks"]["ray_parallel_training"]["state"] != "success" or not artifact.is_file():
                raise HTTPException(status_code=503, detail="SKU model is unavailable for this run")
            forecast_date = request.forecast_date
            features = get_features(pd.DataFrame([{
                "price": request.price, "promotion": request.promotion,
                "day_of_week": forecast_date.weekday(), "month": forecast_date.month,
                "day_of_month": forecast_date.day, "lag_1": history[-1], "lag_7": history[-7],
                "lag_14": history[-14], "rolling_mean_7": np.mean(history[-7:]),
                "rolling_mean_14": np.mean(history),
            }]))
            estimate = float(joblib.load(artifact).predict(features)[0])
            model_name = "SKU XGBoost"
        else:
            estimate = float(get_champion_model().predict(row)[0])
            model_name = "registered champion"
        if not np.isfinite(estimate):
            raise ValueError("Model returned a nonfinite forecast")
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(status_code=422, detail=f"Prediction failed for {request.sku_id}: {error}") from error
    return {"sku_id": request.sku_id, "forecast_date": request.forecast_date.isoformat(), "predicted_sales": max(0.0, estimate), "model": model_name}


@app.get("/metrics", include_in_schema=False)
def metrics():
    registry = CollectorRegistry()

    def gauge(name, description, value, **labels):
        metric = Gauge(name, description, registry=registry, labelnames=tuple(labels))
        (metric.labels(**labels) if labels else metric).set(value)

    status = latest_pipeline_status()
    tasks = status["tasks"] if status else {}
    healthy = all(tasks.get(stage, {}).get("state") == "success" for stage in STAGES)
    gauge("mlops_pipeline_healthy", "All six pipeline stages completed successfully", int(healthy))
    states = {"pending": 0, "running": 1, "success": 2, "failed": 3}
    task_metric = Gauge("mlops_pipeline_task_state", "Task state code", ["task"], registry=registry)
    for stage in STAGES:
        state = tasks.get(stage, {}).get("state", "pending")
        task_metric.labels(stage).set(states.get(state, 0))
    training = tasks.get("ray_parallel_training", {})
    generation = tasks.get("generate_data", {})
    tracking = tasks.get("mlflow_tracking", {})
    for name, description, value in [
        ("total_skus", "Generated SKUs", generation.get("sku_count")),
        ("trained_skus", "Successfully trained SKUs", training.get("trained_skus")),
        ("ray_workers_used", "Distinct Ray workers used in training", training.get("ray_workers")),
        ("ray_peak_tasks", "Peak parallel Ray tasks", training.get("peak_concurrent_tasks")),
        ("training_seconds", "Ray training wall time in seconds", training.get("training_seconds")),
        ("mlflow_runs", "Finished MLflow runs for this pipeline", tracking.get("mlflow_runs")),
    ]:
        if value:
            gauge(f"mlops_{name}", description, float(value))

    if status:
        gauge("mlops_pipeline_run_info", "Latest pipeline run identifier", 1, run_id=status["run_id"])
        path = PROJECT_ROOT / "results" / status["run_id"] / "model_metrics.csv"
        if path.is_file():
            performance = Gauge("mlops_model_metric", "Forecast evaluation metric",
                                ["split", "metric"], registry=registry)
            for row in pd.read_csv(path).itertuples():
                for metric in ("mae", "rmse", "mape", "wape"):
                    value = getattr(row, metric)
                    if np.isfinite(value):
                        performance.labels(row.split, metric).set(value)

    service_metric = Gauge("mlops_service_healthy", "Current service probe", ["service"], registry=registry)
    for row in service_health():
        service_metric.labels(row["service"]).set(int(row["healthy"]))
    return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)
