"""Standalone inference for the existing three-family run's XGBoost models."""
import os
from contextlib import asynccontextmanager
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Annotated
from zipfile import ZipFile

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from xgboost import Booster

from scripts.render_models import BUNDLE, HISTORY, MEMBERS, check_bundle, read_history


PUBLIC_UI = Path(".launcher/public-ui")
PUBLIC_FILES = {"app.css", "app.js", "sigmoid-logo.png"}


@asynccontextmanager
async def lifespan(app):
    check_bundle(BUNDLE)
    load_model("SKU_001")
    app.state.history = None
    if os.getenv("FORECAST_PUBLIC_UI") == "1":
        for name in PUBLIC_FILES | {"index.html"}:
            if not (PUBLIC_UI / name).is_file():
                raise RuntimeError(f"Frontend asset missing: {name}")
        app.state.history = read_history(HISTORY)
    yield
    load_model.cache_clear()


app = FastAPI(title="SKU Demand Forecast API", version="1.0.0", lifespan=lifespan)
origin = os.environ.get("FORECAST_FRONTEND_ORIGIN")
if origin:
    app.add_middleware(CORSMiddleware, allow_origins=[origin],
                       allow_methods=["GET", "POST"], allow_headers=["Content-Type"])


@app.middleware("http")
async def limit_prediction_body(request: Request, call_next):
    if request.method == "POST" and request.url.path == "/predict":
        length = request.headers.get("content-length", "")
        if not length.isascii() or not length.isdigit():
            return JSONResponse({"detail": "Content-Length required"}, status_code=411)
        if len(length) > 4 or int(length) > 4096:
            return JSONResponse({"detail": "Request exceeds 4096 bytes"}, status_code=413)
    return await call_next(request)


Demand = Annotated[float, Field(ge=0, le=1e9, allow_inf_nan=False)]


class PredictionRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [{
        "sku_id": "SKU_001", "price": 20, "promotion": 0,
        "history": [50, 51, 52, 49, 48, 50, 52, 50, 51, 52, 49, 48, 50, 52],
    }]})
    sku_id: str = Field(pattern=r"^SKU_[0-9]{3}$")
    forecast_date: date = Field(default_factory=date.today)
    price: float = Field(gt=0, le=1e9, allow_inf_nan=False)
    promotion: int = Field(ge=0, le=1)
    history: list[Demand] | None = Field(default=None, min_length=14, max_length=14)
    lag_1: Demand = 0
    lag_7: Demand = 0
    lag_14: Demand = 0


@lru_cache(maxsize=24)
def load_model(sku_id):
    with ZipFile(BUNDLE) as archive:
        model = Booster(params={"nthread": 1}, model_file=bytearray(archive.read(f"{sku_id}.ubj")))
    model.set_param({"nthread": 1})
    return model


@app.get("/health")
def health():
    return {"status": "ok", "models": len(MEMBERS), "commit": os.getenv("RENDER_GIT_COMMIT")}


@app.post("/predict")
def predict(request: PredictionRequest):
    """Forecast one SKU using 14 consecutive prior observations, oldest first."""
    if f"{request.sku_id}.ubj" not in MEMBERS:
        raise HTTPException(404, "Unknown SKU")
    day = request.forecast_date
    history = request.history or [request.lag_14] * 7 + [request.lag_7] * 6 + [request.lag_1]
    features = np.asarray([[day.weekday(), day.month, request.price, request.promotion,
                            history[-1], history[-7], history[-14],
                            np.mean(history[-7:]), np.mean(history)]], dtype=np.float32)
    estimate = float(load_model(request.sku_id).inplace_predict(features)[0])
    if not np.isfinite(estimate):
        raise HTTPException(503, "Forecast unavailable")
    return {"sku_id": request.sku_id, "forecast_date": day.isoformat(),
            "predicted_sales": max(0.0, estimate), "model": "SKU XGBoost"}


@app.get("/api/results", include_in_schema=False)
def historical_results(request: Request, sku: str = ""):
    history = getattr(request.app.state, "history", None)
    if history is None:
        raise HTTPException(404, "Historical results unavailable")
    selected = sku if sku in history["samplesBySku"] else history["skus"][0]
    return {"result": {
        "airflowRun": history["airflowRun"], "summary": history["summary"], "metrics": history["metrics"],
        "skus": history["skus"], "selected": selected, "samples": history["samplesBySku"][selected],
        "report": "Completed local Airflow evaluation on generated retail data. Live forecasts use XGBoost.",
    }}


@app.get("/api/download", include_in_schema=False)
def historical_download(request: Request):
    if getattr(request.app.state, "history", None) is None:
        raise HTTPException(404, "Historical results unavailable")
    return FileResponse(HISTORY, filename=HISTORY.name, media_type="application/gzip")


@app.get("/", include_in_schema=False)
@app.get("/{asset}", include_in_schema=False)
def frontend(request: Request, asset: str = "index.html"):
    if getattr(request.app.state, "history", None) is None or asset not in PUBLIC_FILES | {"index.html"}:
        raise HTTPException(404)
    return FileResponse(PUBLIC_UI / asset, headers={
        "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer",
        "Content-Security-Policy": "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                                   "img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'",
    })
