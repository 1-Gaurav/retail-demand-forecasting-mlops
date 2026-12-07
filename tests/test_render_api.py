"""HTTP validation and optional parity checks against trained artifacts."""
import json
import os
from pathlib import Path
import socket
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
                        return response.status, json.load(response)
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
