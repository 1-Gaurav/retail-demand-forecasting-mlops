"""HTTP validation and optional parity checks against trained artifacts."""
import json
import os
import socket
from pathlib import Path
from threading import Thread
from time import monotonic, sleep
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pytest
import uvicorn
from xgboost import Booster

from src import render_api

PAYLOAD = {"sku_id": "SKU_001", "price": 20, "promotion": 0,
           "forecast_date": "2026-12-07", "history": list(range(50, 64))}


@pytest.fixture
def api_server(request):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(render_api.app, log_level="error", lifespan=request.param))
        thread = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            deadline = monotonic() + 10
            while thread.is_alive() and not server.started and monotonic() < deadline:
                sleep(0.02)
            assert server.started

            def send(path, payload=None):
                data = json.dumps(payload).encode() if isinstance(payload, dict) else payload
                message = Request(f"http://127.0.0.1:{port}" + path, data=data,
                                  headers={"Content-Type": "application/json"})
                try:
                    with urlopen(message, timeout=5) as response:
                        if response.headers.get_content_type() == "application/json":
                            return response.status, json.load(response)
                        return response.status, response.read().decode()
                except HTTPError as error:
                    with error:
                        return error.code, json.load(error)

            yield send
        finally:
            server.should_exit = True
            thread.join(timeout=10)


@pytest.mark.parametrize("api_server", ["off"], indirect=True)
def test_rejects_unknown_skus_invalid_history_and_oversized_requests(api_server):
    assert api_server("/predict", {**PAYLOAD, "sku_id": "SKU_101"})[0] == 404
    assert api_server("/predict", {**PAYLOAD, "history": [1] * 13})[0] == 422
    assert api_server("/predict", {**PAYLOAD, "history": [-1] * 14})[0] == 422
    assert api_server("/predict", b" " * 4097)[0] == 413
    assert api_server("/metrics")[0] == 404


@pytest.mark.parametrize("api_server", ["on"], indirect=True)
def test_frontend_survives_missing_artifacts_and_recovers_history(api_server, tmp_path, monkeypatch):
    monkeypatch.setenv("FORECAST_PUBLIC_UI", "1")
    monkeypatch.setattr(render_api, "PUBLIC_UI", tmp_path)
    monkeypatch.setattr(render_api, "BUNDLE", tmp_path / "missing-models.zip")
    monkeypatch.setattr(render_api, "HISTORY", tmp_path / "missing-history.gz")
    for name in render_api.PUBLIC_FILES | {"index.html"}:
        (tmp_path / name).write_text("frontend", encoding="utf-8")
    render_api.historical_snapshot.cache_clear()

    try:
        assert api_server("/") == (200, "frontend")
        assert api_server("/ready")[0] == 200
        assert api_server("/health")[1]["status"] == "degraded"
        assert api_server("/predict", PAYLOAD)[0] == 503
        assert api_server("/api/results")[0] == 503

        snapshot = {"skus": ["SKU_001"], "samplesBySku": {"SKU_001": []},
                    "airflowRun": "test", "summary": {}, "metrics": {}}
        monkeypatch.setattr(render_api, "read_history", lambda _: snapshot)
        assert api_server("/api/results")[1]["result"]["selected"] == "SKU_001"
        assert api_server("/app.js")[0] == 200
    finally:
        render_api.historical_snapshot.cache_clear()


@pytest.mark.skipif(not os.getenv("FORECAST_TEST_RUN"), reason="Trained bundle is required")
@pytest.mark.parametrize("api_server", ["on"], indirect=True)
def test_exported_models_match_all_original_predictions(api_server):
    run = Path(os.environ["FORECAST_TEST_RUN"])
    features = np.array([[0, 12, 20, 0, 63, 57, 50, 60, 56.5]], dtype=np.float32)
    assert api_server("/health")[1]["models"] == 100
    for name in sorted(render_api.MEMBERS):
        sku = name[:-4]
        source = run / "xgboost" / "models" / f"{sku}.json"
        original = Booster(params={"nthread": 1}, model_file=bytearray(source.read_bytes()))
        status, prediction = api_server("/predict", {**PAYLOAD, "sku_id": sku})
        assert status == 200
        assert prediction["predicted_sales"] == max(0, float(original.inplace_predict(features)[0]))
