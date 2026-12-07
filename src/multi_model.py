"""Ray-parallel, leakage-safe multi-family SKU forecasting and reporting."""

from __future__ import annotations

from contextlib import suppress
import json
from importlib.metadata import version
import os
import shlex
import tempfile
import time
from pathlib import Path
from zipfile import is_zipfile

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]


def _save_xgboost_model(model, path):
    # Serialize in memory so XGBoost's native file writer never opens the Windows bind mount.
    model_bytes = model.get_booster().save_raw(raw_format="json")
    for attempt in range(4):
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".json.tmp", delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(model_bytes)
            os.replace(temporary, path)
            return
        except OSError:
            if attempt == 3:
                raise
            time.sleep(0.25 * (attempt + 1))
        finally:
            if temporary is not None:
                with suppress(OSError):
                    temporary.unlink(missing_ok=True)


class RayTrainingError(RuntimeError):
    """Carries actual task results so monitoring can report failures accurately."""

    def __init__(self, failures, completed):
        self.failures = failures
        self.completed = completed
        super().__init__(f"Ray completed {completed} of 300 model/SKU tasks; {len(failures)} failed")


def _score(actual, predicted):
    actual, predicted = np.asarray(actual, dtype=float), np.maximum(0, np.asarray(predicted, dtype=float))
    error = predicted - actual
    nonzero = actual != 0
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "mse": float(mean_squared_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "mape": float(np.mean(np.abs(error[nonzero] / actual[nonzero])) * 100) if nonzero.any() else None,
        "wape": float(np.abs(error).sum() / np.abs(actual).sum() * 100) if np.abs(actual).sum() else None,
        "r2": float(r2_score(actual, predicted)) if len(actual) > 1 and np.var(actual) else None,
        "forecast_bias": float(np.mean(error)),
    }


def _forecast_one(family, sku, frame, run_dir, split_day, validation_end):
    """Fit one SKU model using only pre-validation observations, then forecast forward."""
    frame = frame.sort_values("date").reset_index(drop=True)
    train = frame.iloc[:split_day].copy()
    valid = frame.iloc[split_day:validation_end].copy()
    test = frame.iloc[validation_end:].copy()
    horizon = pd.concat([valid, test], ignore_index=True)
    y = train.sales.to_numpy(dtype=float)
    started = time.perf_counter()
    if family == "xgboost":
        from xgboost import XGBRegressor

        features = ["dow", "month", "price", "promotion", "lag1", "lag7", "lag14", "mean7", "mean14"]
        train["dow"] = train.date.dt.day_of_week
        train["month"] = train.date.dt.month
        for lag in (1, 7, 14): train[f"lag{lag}"] = train.sales.shift(lag)
        train["mean7"] = train.sales.shift(1).rolling(7).mean()
        train["mean14"] = train.sales.shift(1).rolling(14).mean()
        fit = train.copy()
        fit[features] = fit[features].fillna(0)
        model = XGBRegressor(n_estimators=100, max_depth=4, learning_rate=.05, objective="reg:squarederror", n_jobs=1, random_state=17)
        model.fit(fit[features], fit.sales)
        fit_duration = time.perf_counter() - started
        predict_started = time.perf_counter()
        history = list(y)
        values = []
        for row in horizon.itertuples():
            # Match the fitted feature order without allocating a Pandas frame for every forecast date.
            x = np.array([[row.date.day_of_week, row.date.month, row.price, row.promotion,
                           history[-1], history[-7], history[-14], np.mean(history[-7:]),
                           np.mean(history[-14:])]], dtype=np.float32)
            estimate = max(0., float(model.predict(x)[0])); values.append(estimate); history.append(estimate)
        artifact_dir = Path(run_dir) / family / "models"; artifact_dir.mkdir(parents=True, exist_ok=True)
        latency = (time.perf_counter() - predict_started) / len(horizon)
        _save_xgboost_model(model, artifact_dir / f"{sku}.json")
        parameters = {"n_estimators": 100, "max_depth": 4, "learning_rate": .05}
    elif family == "prophet":
        from prophet import Prophet
        model = Prophet(weekly_seasonality=True, yearly_seasonality=True, daily_seasonality=False)
        fit = train.rename(columns={"date": "ds", "sales": "y"})[["ds", "y", "price", "promotion"]]
        model.add_regressor("price"); model.add_regressor("promotion")
        model.fit(fit)
        fit_duration = time.perf_counter() - started
        predict_started = time.perf_counter()
        future = horizon.rename(columns={"date": "ds"})[["ds", "price", "promotion"]]
        values = np.maximum(0, model.predict(future).yhat.to_numpy()).tolist()
        artifact_dir = Path(run_dir) / family / "models"; artifact_dir.mkdir(parents=True, exist_ok=True)
        import joblib
        latency = (time.perf_counter() - predict_started) / len(horizon)
        joblib.dump(model, artifact_dir / f"{sku}.joblib")
        parameters = {"weekly_seasonality": True, "yearly_seasonality": True, "regressors": "price,promotion"}
    else:
        import torch
        from torch import nn
        torch.set_num_threads(1)
        class DemandLSTM(nn.Module):
            def __init__(self):
                super().__init__(); self.lstm = nn.LSTM(1, 12, batch_first=True); self.head = nn.Linear(12, 1)
            def forward(self, x):
                z, _ = self.lstm(x); return self.head(z[:, -1, :])
        scale = max(1., float(np.mean(y)))
        padded = np.concatenate([np.zeros(14, dtype=float), y])
        seq = torch.tensor([padded[i:i+14] / scale for i in range(len(y))], dtype=torch.float32).unsqueeze(-1)
        targets = torch.tensor(y / scale, dtype=torch.float32).unsqueeze(-1)
        torch.manual_seed(17); model = DemandLSTM(); optimizer = torch.optim.Adam(model.parameters(), lr=.01); loss_fn = nn.MSELoss()
        holdout_start = int(len(y) * 0.9)
        best_loss = float("inf")
        remaining_patience = 5
        for epoch in range(40):
            optimizer.zero_grad()
            loss_fn(model(seq[:holdout_start]), targets[:holdout_start]).backward()
            optimizer.step()
            with torch.no_grad():
                loss = loss_fn(model(seq[holdout_start:]), targets[holdout_start:]).item()
            if loss < best_loss - 1e-5:
                best_loss = loss
                best_state = {name: tensor.clone() for name, tensor in model.state_dict().items()}
                remaining_patience = 5
            else:
                remaining_patience -= 1
                if not remaining_patience:
                    break
        model.load_state_dict(best_state)
        model.eval()
        fit_duration = time.perf_counter() - started
        predict_started = time.perf_counter()
        history = list(y); values = []
        for _row in horizon.itertuples():
            with torch.no_grad(): estimate = max(0., float(model(torch.tensor(history[-14:] / np.asarray(scale), dtype=torch.float32).view(1,14,1)).item() * scale))
            values.append(estimate); history.append(estimate)
        artifact_dir = Path(run_dir) / family / "models"; artifact_dir.mkdir(parents=True, exist_ok=True)
        latency = (time.perf_counter() - predict_started) / len(horizon)
        torch.save({"state_dict": model.state_dict(), "scale": scale}, artifact_dir / f"{sku}.pt")
        parameters = {"sequence_length": 14, "hidden_size": 12, "epochs": epoch + 1, "max_epochs": 40, "patience": 5, "learning_rate": .01}
    duration = fit_duration
    # Forecasts are produced sequentially so lag-based families never see future truth.
    actual = horizon.sales.to_numpy(dtype=float)
    predicted = np.asarray(values, dtype=float)
    demand_gap = actual-predicted
    common = pd.DataFrame({"sku_id": sku, "date": horizon.date, "split": ["validation"]*len(valid)+["test"]*len(test),
                           "model": family, "actual": actual, "predicted": predicted,
                           "actual_demand": actual, "predicted_demand": predicted,
                           "absolute_error": np.abs(actual-predicted),
                           "percentage_error": np.divide(np.abs(actual-predicted)*100, np.abs(actual), out=np.full(len(actual), np.nan), where=actual != 0),
                           "naive_predicted": float(y[-1]), "demand_gap": demand_gap,
                           "forecast_status": np.where(demand_gap > 0, "underforecast", np.where(demand_gap < 0, "overforecast", "accurate"))})
    return {"sku_id": sku, "predictions": common.to_dict("records"),
            "training_seconds": duration, "prediction_latency_seconds": latency, "parameters": parameters}


def _fit_on_worker(family, sku, frame, run_dir, split_day, validation_end):
    import ray

    started_at = time.time()
    result = _forecast_one(family, sku, frame, run_dir, split_day, validation_end)
    context = ray.get_runtime_context()
    return {**result, "worker_id": context.get_worker_id(), "node_id": context.get_node_id(),
            "started_at": started_at, "finished_at": time.time()}


def _report(run_dir, predictions, comparison, sku_comparison, best):
    run_dir = Path(run_dir)
    workbook_path = run_dir / "customer_report.xlsx"
    report_paths = [run_dir / name for name in
                    ("customer_report.html", "customer_report.pdf", "actual_vs_predicted.png")]
    if is_zipfile(workbook_path) and all(path.is_file() and path.stat().st_size for path in report_paths):
        return

    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from openpyxl import Workbook
    from openpyxl.drawing.image import Image
    dataset = json.loads((run_dir / "dataset_info.json").read_text(encoding="utf-8"))
    chart = run_dir / "actual_vs_predicted.png"
    test_predictions = predictions[predictions.split == "test"]
    chart_data = test_predictions[test_predictions.model == best["model"]].groupby("date")[["actual", "predicted"]].sum()
    chart_data = chart_data.rename(columns={"predicted": best["model"]+" forecast"})
    for family in ("xgboost", "prophet", "lstm"):
        chart_data[family+" forecast"] = test_predictions[test_predictions.model == family].groupby("date").predicted.sum()
    fig, ax = plt.subplots(figsize=(10, 4)); chart_data.plot(ax=ax); ax.set_title("Actual demand versus model forecasts"); ax.set_ylabel("Units"); fig.tight_layout(); fig.savefig(chart); plt.close(fig)
    top = sku_comparison[sku_comparison.model == best["model"]].sort_values("mae", ascending=False).head(10)
    best_skus = sku_comparison[sku_comparison.model == best["model"]]
    under = int((best_skus.demand_gap > 0).sum()); over = int((best_skus.demand_gap < 0).sum())
    html = run_dir / "customer_report.html"
    html.write_text(f"""<!doctype html><html><head><meta charset='utf-8'><title>Demand Forecast Report</title><style>body{{font:16px Arial;max-width:1100px;margin:40px auto;color:#243247}}table{{border-collapse:collapse}}td,th{{padding:8px;border:1px solid #ccd}}</style></head><body><h1>Demand Forecast Report</h1><p>Dataset: {dataset['rows']:,} daily observations for {dataset['unique_skus']} SKUs. Chronological split: {dataset['train_rows']:,} train, {dataset['validation_rows']:,} validation, {dataset['test_rows']:,} test records ({dataset['train_days_per_sku']}:{dataset['validation_days_per_sku']}:{dataset['test_days_per_sku']} per SKU).</p><p>Run {run_dir.name} evaluated {sku_comparison.sku_id.nunique()} SKUs across three model families. The selected model is <b>{best['model']}</b>, chosen by validation WAPE ({best['validation_wape']:.2f}%).</p><h2>Held-out model comparison</h2>{comparison.to_html(index=False)}<h2>Demand gaps</h2><p>{under} SKU forecasts were below observed demand and may indicate stock-shortage risk; {over} were above observed demand and may indicate excess inventory. These are potential risks only, not confirmed losses.</p><h2>Highest forecast errors</h2>{top.to_html(index=False)}<h2>Actual and forecast demand</h2><img width='900' src='actual_vs_predicted.png'><p>Review stock buffers and promotion plans for high-error SKUs. Compare forecasts with current inventory before action.</p></body></html>""", encoding="utf-8")
    pdf = run_dir / "customer_report.pdf"
    with PdfPages(pdf) as pages:
        fig, ax = plt.subplots(figsize=(11, 8.5)); ax.axis("off"); ax.text(.05,.95,"Demand Forecast Report",fontsize=22,va="top"); ax.text(.05,.85,f"Dataset rows: {dataset['rows']:,}\nUnique SKUs: {dataset['unique_skus']}\nSplit rows (train / validation / test): {dataset['train_rows']:,} / {dataset['validation_rows']:,} / {dataset['test_rows']:,}\nBest model: {best['model']} (selected by validation WAPE)\nValidation WAPE: {best['validation_wape']:.2f}%\nUnderforecasted SKUs: {under} (potential shortage risk)\nOverforecasted SKUs: {over} (potential excess risk)\nThese indicate potential inventory risks, not confirmed financial losses.",va="top",fontsize=13); pages.savefig(fig); plt.close(fig)
        fig, ax = plt.subplots(figsize=(11, 6)); chart_data.plot(ax=ax); ax.set_title("Actual versus predicted demand"); pages.savefig(fig); plt.close(fig)
        fig, ax = plt.subplots(figsize=(11, 6)); ax.axis("off"); ax.table(cellText=comparison.round(3).values, colLabels=comparison.columns, loc="center"); ax.set_title("Model comparison"); pages.savefig(fig); plt.close(fig)
    book = Workbook(write_only=True)
    summary = book.create_sheet("Executive Summary")
    for row in [["Measure", "Result"], ["Total dataset rows", dataset["rows"]], ["Unique SKUs", dataset["unique_skus"]], ["Historical days per SKU", dataset["historical_days_per_sku"]], ["Training records", dataset["train_rows"]], ["Validation records", dataset["validation_rows"]], ["Test records", dataset["test_rows"]], ["SKUs evaluated", int(sku_comparison.sku_id.nunique())], ["Models trained", 3], ["Best model", best["model"]], ["Selection metric", "Validation WAPE"], ["Validation WAPE (%)", best["validation_wape"]], ["Underforecast SKUs (potential risk)", under], ["Overforecast SKUs (potential risk)", over], ["Risk interpretation", "Potential inventory risks; not confirmed losses"]]: summary.append(row)
    for name, frame in [("Model Comparison", comparison), ("SKU Analysis", sku_comparison), ("Predictions", predictions)]:
        ws = book.create_sheet(name); ws.append(list(frame.columns));
        for row in frame.itertuples(index=False, name=None): ws.append([None if pd.isna(v) else v for v in row])
    ws = book.create_sheet("Charts"); ws.append(["Actual and predicted demand chart"]); ws.add_image(Image(str(chart)), "A3")
    temporary_workbook = workbook_path.with_name("customer_report.tmp.xlsx")
    book.save(temporary_workbook)
    temporary_workbook.replace(workbook_path)


def train_models(data_path, run_id, ray_address=None, cpu_budget=2):
    """Train 300 SKU-family models via Ray and persist predictions and model artifacts."""
    import ray
    from src.ingest_data import load_sales_data, validate_sales_data

    data = load_sales_data(data_path)
    validate_sales_data(data, expected_days=720)
    sku_ids = sorted(data.sku_id.unique())
    days = 720
    split_day = 504
    validation_end = 612
    started = time.perf_counter()
    run_dir = ROOT / "results" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "dataset_info.json").write_text(json.dumps({"rows": int(len(data)), "unique_skus": len(sku_ids), "historical_days_per_sku": days, "start_date": str(data.date.min().date()), "end_date": str(data.date.max().date()), "train_days_per_sku": split_day, "validation_days_per_sku": validation_end-split_day, "test_days_per_sku": days-validation_end, "train_rows": split_day*len(sku_ids), "validation_rows": (validation_end-split_day)*len(sku_ids), "test_rows": (days-validation_end)*len(sku_ids)}, indent=2), encoding="utf-8")
    connected = False
    if not ray.is_initialized():
        ray.init(**({"address": ray_address} if ray_address else {"num_cpus": cpu_budget, "include_dashboard": False}))
        connected = True
    resources = ray.cluster_resources()
    if resources.get("CPU", 0) < 1:
        raise RuntimeError("Ray has no CPU slots available for training. Check worker registration.")
    distributed = resources.get("mlops_worker", 0) > 0
    if distributed:
        # One fit at a time per worker. The head runs the driver and tracks results.
        remote_fit = ray.remote(num_cpus=1, memory=384 * 1024 * 1024,
                                resources={"mlops_worker": 1},
                                scheduling_strategy="SPREAD")(_fit_on_worker)
        high_memory_fit = remote_fit
    else:
        remote_fit = ray.remote(num_cpus=1)(_fit_on_worker)
        high_memory_fit = ray.remote(num_cpus=min(2, max(1, int(resources.get("CPU", 1)))),
                                     scheduling_strategy="SPREAD")(_fit_on_worker)
    models = ["xgboost", "prophet", "lstm"]
    sku_frames = {sku: ray.put(group) for sku, group in data.groupby("sku_id", sort=True)}
    job_map = {}
    for family in models:
        fit = remote_fit if family == "xgboost" else high_memory_fit
        for sku, frame in sku_frames.items():
            ref = fit.options(name=f"{family}:{sku}").remote(
                family, sku, frame, str(run_dir), split_day, validation_end)
            job_map[ref] = (family, sku)
    task_count = len(job_map)
    successful = []; failures = []
    try:
        pending = list(job_map)
        while pending:
            ready, pending = ray.wait(pending, num_returns=1)
            ref = ready[0]; family, sku = job_map.pop(ref)
            try:
                successful.append((family, sku, ray.get(ref)))
            except Exception as error:
                failures.append({"model": family, "sku_id": sku, "error_type": type(error).__name__, "message": str(error)})
    finally:
        if connected: ray.shutdown()
    prediction_rows = [dict(row, model=family) for family, _, result in successful for row in result["predictions"]]
    prediction_columns = ["sku_id", "date", "split", "model", "actual", "predicted", "actual_demand", "predicted_demand", "absolute_error", "percentage_error", "naive_predicted", "demand_gap", "forecast_status"]
    predictions = pd.DataFrame(prediction_rows, columns=prediction_columns)
    for family in models:
        family_results = [result for model, _, result in successful if model == family]
        family_predictions = predictions[predictions.model == family]
        family_dir = run_dir / family; family_dir.mkdir(parents=True, exist_ok=True)
        family_predictions.to_csv(family_dir / "predictions.csv", index=False)
        report_columns = ["sku_id", "date", "model", "actual_demand", "predicted_demand", "absolute_error", "percentage_error", "demand_gap", "forecast_status", "naive_predicted"]
        validation_predictions = family_predictions[family_predictions.split == "validation"][report_columns]
        test_predictions = family_predictions[family_predictions.split == "test"][report_columns]
        validation_predictions.to_csv(family_dir / "validation_predictions.csv", index=False)
        test_predictions.to_csv(family_dir / "test_predictions.csv", index=False)
        # Keep only training metadata here; validation selects the champion before test scoring.
        details = [{"sku_id": r["sku_id"], "training_seconds": r["training_seconds"], "prediction_latency_seconds": r["prediction_latency_seconds"], "parameters": r["parameters"], "historical_days_per_sku": days} for r in family_results]
        (family_dir / "training_details.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    all_validation = pd.concat([pd.read_csv(run_dir/family/"validation_predictions.csv", parse_dates=["date"]) for family in models], ignore_index=True)
    all_test = pd.concat([pd.read_csv(run_dir/family/"test_predictions.csv", parse_dates=["date"]) for family in models], ignore_index=True)
    all_validation.to_csv(run_dir/"validation_predictions.csv", index=False)
    all_test.to_csv(run_dir/"test_predictions.csv", index=False)
    (run_dir / "failed_tasks.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
    elapsed = time.perf_counter() - started
    (run_dir / "training_wall_time.json").write_text(json.dumps({"seconds": elapsed}), encoding="utf-8")
    task_rows = [{"model": family, "sku_id": sku, "status": "success",
                  "training_seconds": result["training_seconds"], "worker_id": result["worker_id"],
                  "node_id": result["node_id"],
                  "started_at": result["started_at"], "finished_at": result["finished_at"]}
                 for family, sku, result in successful]
    task_rows.extend(dict(failure, status="failed") for failure in failures)
    pd.DataFrame(task_rows).to_csv(run_dir / "ray_training_results.csv", index=False)
    _track_sku_runs(run_id, run_dir, successful, failures)
    if failures:
        raise RayTrainingError(failures, len(successful))
    events = [(result[key], change) for _, _, result in successful
              for key, change in (("started_at", 1), ("finished_at", -1))]
    running = peak = 0
    for _, change in sorted(events):
        running += change
        peak = max(peak, running)
    return {"run_dir": str(run_dir), "tasks": task_count, "completed_tasks": len(successful),
            "trained_skus": len(sku_ids), "ray_workers": len({row["worker_id"] for row in task_rows}),
            "ray_nodes": len({row["node_id"] for row in task_rows}),
            "peak_concurrent_tasks": peak, "training_seconds": elapsed}


def submit_training_job(data_path, run_id, dashboard_url):
    """Submit the real training driver to Ray Jobs so Dashboard retains its job and task history."""
    from ray.job_submission import JobStatus, JobSubmissionClient

    # The SDK otherwise prefers the inherited Ray Client address over its URL argument.
    previous_dashboard = os.environ.get("RAY_API_SERVER_ADDRESS")
    os.environ["RAY_API_SERVER_ADDRESS"] = dashboard_url
    try:
        client = JobSubmissionClient(dashboard_url)
    finally:
        if previous_dashboard is None:
            del os.environ["RAY_API_SERVER_ADDRESS"]
        else:
            os.environ["RAY_API_SERVER_ADDRESS"] = previous_dashboard
    from requests.exceptions import ConnectionError, Timeout

    def read_job(operation):
        deadline = time.monotonic() + 120
        while True:
            try:
                return operation()
            except (ConnectionError, Timeout):
                if time.monotonic() >= deadline:
                    raise
                time.sleep(4)

    prefix = f"sku-forecast-{run_id}-"
    existing = [job.submission_id for job in read_job(client.list_jobs)
                if (job.submission_id or "").startswith(prefix)
                and job.status not in (JobStatus.FAILED, JobStatus.STOPPED)]
    if existing:
        submission_id = max(existing)
        print(f"Following existing Ray job {submission_id}", flush=True)
    else:
        submission_id = f"{prefix}{time.time_ns()}"
        # The image already includes the training environment. Only the driver needs the tracking URL.
        command = ["env", f"MLFLOW_TRACKING_URI={os.environ['MLFLOW_TRACKING_URI']}",
                   "/opt/airflow/mlops-venv/bin/python", "-m", "src.multi_model",
                   "--data", str(data_path), "--run-id", run_id, "--training-only"]
        client.submit_job(entrypoint=f"cd {shlex.quote(str(ROOT))} && exec {shlex.join(command)}",
                          submission_id=submission_id)
        print(f"Submitted Ray job {submission_id}", flush=True)
    try:
        while True:
            job = read_job(lambda: client.get_job_info(submission_id))
            if job.status == JobStatus.SUCCEEDED:
                summary_path = ROOT / "results" / run_id / "ray_job_summary.json"
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                summary["ray_submission_id"] = submission_id
                summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
                return summary
            if job.status in (JobStatus.FAILED, JobStatus.STOPPED):
                logs = read_job(lambda: client.get_job_logs(submission_id))[-12000:]
                raise RuntimeError(f"Ray job {submission_id} {job.status}: {job.message or ''}\n{logs}")
            time.sleep(4)
    except KeyboardInterrupt:
        with suppress(Exception):
            client.stop_job(submission_id)
        raise


def evaluate_register_report(run_id):
    """Select by validation WAPE before opening test predictions for final scoring."""
    run_dir = ROOT / "results" / run_id
    models = ["xgboost", "prophet", "lstm"]
    validation_frames = {}
    detail_by_family = {}
    validation_rows = []
    for family in models:
        records = json.loads((run_dir / family / "training_details.json").read_text(encoding="utf-8"))
        validation_frame = pd.read_csv(run_dir / family / "validation_predictions.csv", parse_dates=["date"])
        validation_frame = validation_frame.rename(columns={"actual_demand": "actual", "predicted_demand": "predicted"}).assign(split="validation")
        validation_frames[family] = validation_frame
        detail_by_family[family] = records
        validation_score = _score(validation_frame.actual, validation_frame.predicted)
        history_days = int(records[0]["historical_days_per_sku"])
        train_days = int(history_days*.70); validation_days = int(history_days*.15)
        validation_rows.append({"model": family, **{"validation_"+key:value for key,value in validation_score.items()},
                                "training_seconds": sum(item["training_seconds"] for item in records),
                                "prediction_latency_seconds": float(np.mean([item["prediction_latency_seconds"] for item in records])),
                                "successful_skus": len(records), "failed_skus": 100-len(records),
                                "historical_days_per_sku": history_days, "train_days": train_days,
                                "validation_days": validation_days, "test_days": history_days-train_days-validation_days,
                                "dataset_rows": history_days*100, "training_records": train_days*100,
                                "validation_records": validation_days*100, "test_records": (history_days-train_days-validation_days)*100})
    validation_ranking = pd.DataFrame(validation_rows).sort_values("validation_wape").reset_index(drop=True)
    best_family = str(validation_ranking.iloc[0].model)

    # Validation has selected the champion. Test prediction files are first read below,
    # and their metrics are used only for final independent reporting.
    test_frames = {}
    metric_rows = []
    for family in models:
        test_frame = pd.read_csv(run_dir / family / "test_predictions.csv", parse_dates=["date"])
        test_frame = test_frame.rename(columns={"actual_demand": "actual", "predicted_demand": "predicted"}).assign(split="test")
        test_frames[family] = test_frame
        test_score = _score(test_frame.actual, test_frame.predicted)
        validation_row = validation_ranking.loc[validation_ranking.model == family].iloc[0].to_dict()
        baseline = _score(test_frame.actual, test_frame.naive_predicted)
        metrics = {**test_score, "validation_wape": validation_row["validation_wape"],
                   "training_seconds": validation_row["training_seconds"],
                   "prediction_latency_seconds": validation_row["prediction_latency_seconds"],
                   "successful_skus": int(test_frame.sku_id.nunique()),
                   "failed_skus": 100-int(test_frame.sku_id.nunique()), "total_skus": 100,
                   "sku_coverage": float(test_frame.sku_id.nunique()/100),
                   "historical_days_per_sku": validation_row["historical_days_per_sku"],
                   "train_days": validation_row["train_days"], "validation_days": validation_row["validation_days"],
                   "test_days": validation_row["test_days"], "dataset_rows": validation_row["dataset_rows"],
                   "training_records": validation_row["training_records"],
                   "validation_records": validation_row["validation_records"],
                   "test_records": validation_row["test_records"], "naive_baseline_wape": baseline["wape"]}
        (run_dir/family/"metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        metric_rows.append({"model": family, **metrics, **{key: validation_row[key] for key in validation_row if key.startswith("validation_")}})
    predictions = pd.concat([*validation_frames.values(), *test_frames.values()], ignore_index=True)
    comparison = pd.DataFrame(metric_rows).merge(validation_ranking[["model"]].assign(validation_rank=np.arange(1, len(models)+1)), on="model")
    comparison = comparison.sort_values("validation_rank").reset_index(drop=True)
    comparison["validation_rank"] = np.arange(1, len(comparison)+1)
    comparison["test_wape_gap_vs_best"] = comparison.wape-comparison.iloc[0].wape
    comparison["test_wape_gap_vs_naive"] = comparison.wape-comparison.naive_baseline_wape
    best = {"run_id": run_id, "model": best_family, "selection_metric": "validation_wape", "validation_wape": float(comparison.iloc[0].validation_wape), "test_metrics": json.loads((run_dir / best_family / "metrics.json").read_text())}
    pd.DataFrame([
        {"split": split, "rows": len(frame), **_score(frame.actual, frame.predicted)}
        for split, frame in (("validation", validation_frames[best_family]),
                             ("test", test_frames[best_family]))
    ]).to_csv(run_dir / "model_metrics.csv", index=False)
    comparison.to_csv(run_dir / "model_comparison.csv", index=False)
    comparison.to_json(run_dir / "model_comparison.json", orient="records", indent=2)
    test = predictions[predictions.split == "test"]
    sku_timing = {}
    for family in models:
        details = json.loads((run_dir / family / "training_details.json").read_text(encoding="utf-8"))
        sku_timing.update({(family, item["sku_id"]): item for item in details})
    sku_rows = []
    for (family, sku), group in test.groupby(["model", "sku_id"]):
        scores = _score(group.actual, group.predicted)
        naive_score = _score(group.actual, group.naive_predicted)
        sku_rows.append({"model": family, "sku_id": sku, "training_status": "success", "successful": 1, "failed": 0, "actual_demand": float(group.actual.sum()), "predicted_demand": float(group.predicted.sum()), "absolute_error": float((group.actual - group.predicted).abs().sum()), "demand_gap": float((group.actual-group.predicted).sum()), **scores, "training_seconds": sku_timing[(family, sku)]["training_seconds"], "prediction_latency_seconds": sku_timing[(family, sku)]["prediction_latency_seconds"], "naive_baseline_wape": naive_score["wape"]})
    sku_comparison = pd.DataFrame(sku_rows)
    sku_comparison["performance_gap_vs_best_wape"] = sku_comparison.apply(lambda r: r.wape-float(comparison.loc[comparison.model==best_family,"wape"].iloc[0]), axis=1)
    validation_by_sku = {
        (family, sku): _score(group.actual, group.predicted)
        for family, frame in validation_frames.items()
        for sku, group in frame.groupby("sku_id")
    }
    for metric in ("mae", "rmse", "mape", "wape", "r2"):
        sku_comparison[f"validation_{metric}"] = [
            validation_by_sku[(row.model, row.sku_id)][metric]
            for row in sku_comparison.itertuples()
        ]
    sku_comparison["sku_best_wape"] = sku_comparison.groupby("sku_id").validation_wape.transform("min")
    sku_comparison["performance_gap_vs_best_for_sku"] = sku_comparison.validation_wape-sku_comparison.sku_best_wape
    sku_comparison.sort_values(["sku_id", "validation_wape", "model"]).drop_duplicates("sku_id").to_csv(
        run_dir / "best_model_per_sku.csv", index=False
    )
    sku_comparison["baseline_wape"] = sku_comparison.naive_baseline_wape
    sku_comparison["gap_vs_naive_wape"] = sku_comparison.wape-sku_comparison.baseline_wape
    sku_comparison["best_model_absolute_error"] = sku_comparison.apply(lambda r: r.mae if r.model==best_family else 0.0, axis=1)
    sku_comparison.to_csv(run_dir / "sku_wise_comparison.csv", index=False)
    (run_dir / "best_model.json").write_text(json.dumps(best, indent=2), encoding="utf-8")
    columns = {
        "model": "Model", "successful_skus": "Trained_SKUs", "failed_skus": "Failed_SKUs",
        **{f"validation_{m}": f"Validation_{m.upper()}" for m in ("mae", "rmse", "mape", "wape", "r2")},
        **{m: f"Test_{m.upper()}" for m in ("mae", "rmse", "mape", "wape", "r2")},
        "training_seconds": "Training_Time_Seconds", "prediction_latency_seconds": "Inference_Time_MS",
    }
    summary = comparison[list(columns)].rename(columns=columns)
    summary["Inference_Time_MS"] *= 1000
    summary["Status"] = np.where(summary.Failed_SKUs.eq(0), "success", "partial")
    summary.to_csv(run_dir / "model_training_summary.csv", index=False)
    sku_comparison.to_csv(run_dir / "sku_wise_model_comparison.csv", index=False)
    predictions.to_csv(run_dir / "all_model_predictions.csv", index=False)
    test.to_csv(run_dir / "actual_vs_predicted.csv", index=False)
    for family in models:
        sku_comparison[sku_comparison.model == family].to_csv(run_dir / f"{family}_results.csv", index=False)
    _report(run_dir, predictions, comparison, sku_comparison, best)
    _log_mlflow(run_id, run_dir, comparison, predictions, best)
    return {"run_dir": str(run_dir), "model_families": models, "best_model": best_family, "comparison": comparison.to_dict("records")}


def _track_sku_runs(run_id, run_dir, successful, failures):
    import mlflow

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow:5000"))
    mlflow.set_experiment("sku-demand-multi-model-fits")
    rows = []
    extensions = {"xgboost": "json", "prophet": "joblib", "lstm": "pt"}
    for family, sku, result in successful:
        metrics = {"training_seconds": result["training_seconds"],
                   "inference_time_ms": 1000 * result["prediction_latency_seconds"]}
        forecasts = pd.DataFrame(result["predictions"])
        for split, frame in forecasts.groupby("split"):
            metrics.update({f"{split}_{key}": value for key, value in
                            _score(frame.actual, frame.predicted).items() if value is not None})
        with mlflow.start_run(run_name=f"{family}-{sku}") as run:
            mlflow.set_tags({"pipeline_run_id": run_id, "model_family": family, "sku_id": sku})
            mlflow.log_params(result["parameters"])
            mlflow.log_metrics(metrics)
            mlflow.log_artifact(str(run_dir / family / "models" / f"{sku}.{extensions[family]}"))
        rows.append({"model": family, "sku_id": sku, "mlflow_run_id": run.info.run_id,
                     "status": "FINISHED", **metrics})
    for failure in failures:
        with mlflow.start_run(run_name=f"{failure['model']}-{failure['sku_id']}") as run:
            mlflow.set_tags({"pipeline_run_id": run_id, "model_family": failure["model"],
                             "sku_id": failure["sku_id"], "failure_type": failure["error_type"]})
            mlflow.log_text(failure["message"], "failure.txt")
            mlflow.end_run(status="FAILED")
        rows.append({**failure, "mlflow_run_id": run.info.run_id, "status": "FAILED"})
    pd.DataFrame(rows).to_csv(run_dir / "mlflow_runs.csv", index=False)


def _log_mlflow(run_id, run_dir, comparison, predictions, best):
    import mlflow
    from mlflow import MlflowClient
    from mlflow.models import infer_signature
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    dataset_info = json.loads((run_dir / "dataset_info.json").read_text(encoding="utf-8"))
    mlflow.set_tracking_uri(tracking_uri)
    experiment = mlflow.set_experiment("sku-demand-multi-model")
    client = MlflowClient()
    registered_name = "sku_demand_forecaster"
    for row in comparison.to_dict("records"):
        family = row["model"]
        previous = client.search_runs(
            [experiment.experiment_id],
            filter_string=f"tags.pipeline_run_id = '{run_id}' AND tags.model_family = '{family}'",
            max_results=1,
        )
        previous_id = previous[0].info.run_id if previous else None
        with mlflow.start_run(run_id=previous_id, run_name=f"{family}-{run_id}") as active:
            mlflow.set_tags({"pipeline_run_id":run_id,"model_family":family,"best_validation_model":str(family==best["model"])})
            family_details = json.loads((run_dir/family/"training_details.json").read_text(encoding="utf-8"))
            model_params = family_details[0]["parameters"]
            mlflow.log_params({"historical_days_per_sku":int(row["historical_days_per_sku"]),"dataset_rows":dataset_info["rows"],"sku_count":dataset_info["unique_skus"],"start_date":dataset_info["start_date"],"end_date":dataset_info["end_date"],"split":"70/15/15 chronological","validation_metric":"WAPE", **{str(key): str(value) for key,value in model_params.items()}})
            mlflow.log_metrics({k:float(v) for k,v in row.items() if isinstance(v,(int,float)) and v is not None and np.isfinite(v)})
            mlflow.log_artifacts(str(run_dir/family), artifact_path=family)
            mlflow.log_artifact(str(run_dir/"dataset_info.json"), artifact_path="dataset")
            for filename in ("model_comparison.csv","sku_wise_comparison.csv","best_model.json","customer_report.xlsx","customer_report.html","customer_report.pdf","actual_vs_predicted.png"):
                mlflow.log_artifact(str(run_dir/filename), artifact_path="reports")
            if family == best["model"]:
                versions = client.search_model_versions(f"name = '{registered_name}'")
                existing = next((item for item in versions if item.run_id == active.info.run_id), None)
                if existing:
                    client.set_registered_model_alias(registered_name, "champion", existing.version)
                    continue
                # Register a pyfunc that loads the selected family artifact for the requested SKU.
                from mlflow.pyfunc import PythonModel
                class ForecastFamily(PythonModel):
                    def load_context(self, context):
                        self.base=Path(context.artifacts["family_dir"])
                    def predict(self, context, model_input, params=None):
                        result=[]
                        from xgboost import XGBRegressor
                        import joblib
                        for _, item in model_input.iterrows():
                            sku=str(item.sku_id); history=list(map(float,item.history[-14:])); date=pd.Timestamp(item.date); price=float(item.price); promotion=int(item.promotion)
                            if family == "xgboost":
                                model=XGBRegressor(); model.load_model(self.base/f"{sku}.json")
                                features=pd.DataFrame([{"dow":date.day_of_week,"month":date.month,"price":price,"promotion":promotion,"lag1":history[-1],"lag7":history[-7],"lag14":history[-14],"mean7":np.mean(history[-7:]),"mean14":np.mean(history[-14:])}])
                                result.append(max(0.,float(model.predict(features)[0])))
                            elif family == "prophet":
                                model=joblib.load(self.base/f"{sku}.joblib")
                                result.append(max(0.,float(model.predict(pd.DataFrame([{"ds":date,"price":price,"promotion":promotion}])).yhat.iloc[0])))
                            else:
                                import torch
                                from torch import nn
                                class DemandLSTM(nn.Module):
                                    def __init__(self): super().__init__(); self.lstm=nn.LSTM(1,12,batch_first=True); self.head=nn.Linear(12,1)
                                    def forward(self,x): z,_=self.lstm(x); return self.head(z[:,-1,:])
                                checkpoint=torch.load(self.base/f"{sku}.pt",map_location="cpu",weights_only=True); model=DemandLSTM(); model.load_state_dict(checkpoint["state_dict"]); model.eval(); scale=float(checkpoint["scale"])
                                with torch.no_grad(): value=float(model(torch.tensor(np.asarray(history[-14:])/scale,dtype=torch.float32).view(1,14,1)).item()*scale)
                                result.append(max(0.,value))
                        return pd.Series(result)
                input_example=pd.DataFrame({"sku_id":["SKU_001"],"history":[list(map(float,[1]*14))],"date":[pd.Timestamp("2025-01-01")],"price":[10.0],"promotion":[0]})
                family_dependencies = {"xgboost": ("xgboost",), "prophet": ("prophet", "joblib"),
                                       "lstm": ("torch",)}
                requirements = [f"{package}=={version(package)}" for package in
                                ("mlflow", "cloudpickle", "numpy", "pandas", *family_dependencies[family])]
                if family == "lstm" and "+cpu" in version("torch"):
                    requirements.insert(0, "--extra-index-url https://download.pytorch.org/whl/cpu")
                info = mlflow.pyfunc.log_model(
                    name="sku-demand-champion", python_model=ForecastFamily(),
                    artifacts={"family_dir": str(run_dir / family / "models")},
                    input_example=input_example, signature=infer_signature(input_example, [1.0]),
                    pip_requirements=requirements, registered_model_name=registered_name,
                )
                client.set_registered_model_alias(registered_name, "champion", str(info.registered_model_version))



def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--ray-address", default="auto")
    parser.add_argument("--training-only", action="store_true")
    args = parser.parse_args()
    if not args.run_id.isascii() or not args.run_id.replace("_", "").isalnum():
        parser.error("Run ID must contain only ASCII letters, digits and underscores")
    run_dir = ROOT / "results" / args.run_id
    if run_dir.exists() and not args.training_only:
        parser.error("Choose a new run ID to preserve existing results")
    summary = train_models(args.data, args.run_id, ray_address=args.ray_address)
    if args.training_only:
        (run_dir / "ray_job_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    else:
        evaluate_register_report(args.run_id)


if __name__ == "__main__":
    main()
