"""Start and verify the exact three-family local demo through real service APIs."""

import base64
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
from datetime import datetime
from urllib.error import HTTPError
from urllib.parse import quote, urlencode
from urllib.request import Request, build_opener, ProxyHandler

DAG = "/api/v2/dags/sku_forecasting_pipeline"
TASKS = {
    "generate_data", "validate_data", "preprocess_data", "ray_parallel_training",
    "mlflow_tracking", "evaluate_and_save_results",
}
FAMILIES = {"xgboost": "json", "prophet": "joblib", "lstm": "pt"}
COMPOSE = [os.environ.get("MLOPS_DOCKER_CLI", "docker"), "compose",
           "--env-file", ".env.local", "-f", "compose.local.yaml"]
HTTP = build_opener(ProxyHandler({}))
WINDOWS_CURL = shutil.which("curl.exe")
PORTS = {"airflow": 8080, "mlflow": 5000, "ray": 8265, "prometheus": 9090,
         "grafana": 3000, "api": 8000, "launcher": 4173}
PENDING_RUN = Path(".launcher/demo-pending-run")


def port(service):
    return int(os.environ.get(f"MLOPS_{service.upper()}_PORT", PORTS[service]))


def request(service, path, *, body=None, method=None, auth=None, raw=False, timeout=10):
    headers = {"Accept": "application/json"}
    if auth:
        headers["Authorization"] = auth
    data = None
    if body is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(body).encode()
    url = f"http://127.0.0.1:{port(service)}{path}"
    try:
        with HTTP.open(Request(url, data=data, headers=headers, method=method), timeout=timeout) as response:
            content = response.read()
    except OSError:
        if not WINDOWS_CURL or (service != "launcher" and COMPOSE[0] != "docker.exe"):
            raise
        # Windows and WSL can have separate loopback interfaces.
        command = [WINDOWS_CURL, "--fail", "--silent", "--noproxy", "*", "--max-time", str(timeout)]
        if method:
            command += ["--request", method]
        for key, value in headers.items():
            if key != "Authorization":
                command += ["--header", f"{key}: {value}"]
        if data is not None:
            command += ["--data-binary", "@" + "-"]
        if auth:
            # curl reads the authorization header and body from a config passed on stdin.
            command = [WINDOWS_CURL, "--config", "-"]
            settings = [f"url = {json.dumps(url)}", "fail", "silent", 'noproxy = "*"',
                        f"max-time = {timeout}", f'header = {json.dumps("Authorization: " + auth)}']
            if method:
                settings.append(f"request = {json.dumps(method)}")
            if data is not None:
                settings += ['header = "Content-Type: application/json"',
                             f"data-binary = {json.dumps(data.decode())}"]
            stdin = ("\n".join(settings) + "\n").encode()
        else:
            command.append(url)
            stdin = data
        probe = subprocess.run(command, input=stdin, capture_output=True, check=False)
        if probe.returncode:
            raise
        content = probe.stdout
    return content if raw else json.loads(content)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def retry(label, check, seconds=180):
    deadline = time.monotonic() + seconds
    last_error = "probe returned an incomplete result"
    while time.monotonic() < deadline:
        try:
            result = check()
            if result:
                return result
        except (OSError, ValueError, KeyError, RuntimeError) as error:
            last_error = str(error)
        time.sleep(3)
    raise RuntimeError(f"{label}: {last_error}")


def frontend_port():
    value = os.environ.get("MLOPS_LAUNCHER_PORT")
    if value:
        return int(value)
    environment = subprocess.check_output(
        [*COMPOSE, "config", "--environment"], text=True
    )
    variables = dict(line.split("=", 1) for line in environment.splitlines() if "=" in line)
    return int(variables.get("MLOPS_LAUNCHER_PORT", PORTS["launcher"]))


def available(port_number):
    try:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", port_number))
        return True
    except OSError:
        return False


def preflight(config):
    wanted = {
        name: config["services"][name]["ports"][0]["published"]
        for name in PORTS if name != "launcher"
    }
    wanted["launcher"] = frontend_port()
    require(len({int(value) for value in wanted.values()}) == len(wanted),
            "Two local services publish the same port. Set distinct MLOPS_*_PORT values in .env.local.")
    for name, value in wanted.items():
        number = int(value)
        require(1024 <= number <= 65535, f"Invalid local port for {name}: {number}")
        if name == "launcher" or available(number):
            continue
        active = subprocess.run([*COMPOSE, "port", name, str(PORTS[name])],
                                capture_output=True, text=True, check=False)
        require(active.returncode == 0 and active.stdout.strip().endswith(f":{number}"),
                f"{name} cannot use port {number}. Set MLOPS_{name.upper()}_PORT in .env.local.")


def frontend_identity():
    root = str(Path.cwd()) + os.sep
    alternatives = [root.lower() if os.name == "nt" else root]
    kernel_release = Path("/proc/sys/kernel/osrelease")
    if kernel_release.is_file() and "microsoft" in kernel_release.read_text().lower():
        windows = subprocess.run(["wslpath", "-w", str(Path.cwd())],
                                 text=True, capture_output=True, check=False).stdout.strip()
        if windows:
            alternatives.append((windows + "\\").lower())
    return request("launcher", "/api/identity")["projectId"] in {
        hashlib.sha256(path.encode()).hexdigest() for path in alternatives
    }


def frontend_ready():
    return (frontend_identity()
            and b'id="root"' in request("launcher", "/", raw=True)
            and bool(request("launcher", "/app.js", raw=True))
            and bool(request("launcher", "/app.css", raw=True)))


def airflow_ready():
    health = request("airflow", "/api/v2/monitor/health")
    return all(health[key]["status"] == "healthy"
               for key in ("metadatabase", "scheduler", "dag_processor", "triggerer"))


def ray_ready():
    data = request("ray", "/api/v0/nodes")["data"]["result"]["result"]
    return any(node["state"] == "ALIVE" and node["is_head_node"] for node in data)


def prometheus_ready():
    targets = request("prometheus", "/api/v1/targets")["data"]["activeTargets"]
    return {"mlops-api", "ray", "prometheus"} <= {
        target["labels"]["job"] for target in targets if target["health"] == "up"
    }


def airflow_credentials():
    container = os.environ.get("MLOPS_AIRFLOW_CONTAINER")
    airflow_exec = [COMPOSE[0], "exec", container] if container else [*COMPOSE, "exec", "-T", "airflow"]
    passwords = json.loads(subprocess.check_output(
        [*airflow_exec, "cat",
         "/tmp/airflow/simple_auth_manager_passwords.json.generated"], text=True
    ))
    airflow_password = passwords["admin"]
    token = request("airflow", "/auth/token", body={
        "username": "admin", "password": airflow_password,
    })["access_token"]
    airflow_auth = f"Bearer {token}"
    request("airflow", "/api/v2/dags?limit=1", auth=airflow_auth)
    return airflow_password, airflow_auth


def grafana_credentials(*, reset_grafana=True):
    grafana_password = subprocess.check_output(
        [*COMPOSE, "exec", "-T", "grafana", "printenv", "GF_SECURITY_ADMIN_PASSWORD"],
        text=True
    ).strip()
    grafana_auth = "Basic " + base64.b64encode(f"admin:{grafana_password}".encode()).decode()
    try:
        user = request("grafana", "/api/user", auth=grafana_auth)
    except HTTPError as error:
        if error.code != 401 or not reset_grafana:
            raise
        print("Synchronizing the persisted Grafana admin password with the local Compose setting.",
              flush=True)
        subprocess.run(
            [*COMPOSE, "exec", "-T", "grafana", "grafana", "cli", "admin",
             "reset-admin-password", "--password-from-stdin"],
            input=grafana_password + "\n", text=True, check=True,
        )
        user = request("grafana", "/api/user", auth=grafana_auth)
    require(user["login"] == "admin", "Grafana did not authenticate the admin account")
    return grafana_password, grafana_auth


def credentials():
    airflow_password, airflow_auth = airflow_credentials()
    grafana_password, grafana_auth = grafana_credentials()
    return airflow_password, grafana_password, airflow_auth, grafana_auth


def summary(airflow_password, grafana_password):
    rows = [
        ("Airflow", "airflow", "/", airflow_password),
        ("MLflow", "mlflow", "/", None),
        ("Ray", "ray", "/", None),
        ("Prometheus", "prometheus", "/targets", None),
        ("Grafana", "grafana", "/d/local_mlops_overview", grafana_password),
        ("FastAPI", "api", "/docs", None),
        ("Frontend", "launcher", "/", None),
    ]
    print("\n+- Local MLOps services ----------------------------------------------")
    for label, service, page, password in rows:
        print(f"| OK {label:<11} http://localhost:{port(service)}{page}")
        if password:
            print(f"|   Username admin   Password {password}")
    print("+---------------------------------------------------------------------", flush=True)


def run_pipeline(auth, retry_interrupted=True, *, fresh=False):
    retry("Airflow DAG registration", lambda: request("airflow", DAG, auth=auth))
    request("airflow", DAG, method="PATCH", body={"is_paused": False}, auth=auth)
    runs_path = DAG + "/dagRuns"
    active_query = urlencode([("state", "queued"), ("state", "running")])
    active = request("airflow", f"{runs_path}?{active_query}", auth=auth)["dag_runs"]
    if fresh:
        require(not active, "An Airflow pipeline is already queued or running.")
    resumed = not fresh and (bool(active) or PENDING_RUN.is_file())
    if active:
        require(len(active) == 1 and active[0]["conf"].get("all_models") is True,
                "Another Airflow pipeline is active. Wait for it to finish before launching the demo.")
        run_id = active[0]["dag_run_id"]
        print(f"Following active Airflow run {run_id}", flush=True)
    elif not fresh and PENDING_RUN.is_file():
        run_id = PENDING_RUN.read_text(encoding="utf-8").strip()
        print(f"Resuming verification of Airflow run {run_id}", flush=True)
    else:
        run_id = "demo_" + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + f"_{os.getpid()}"
        request("airflow", runs_path,
                body={"dag_run_id": run_id, "logical_date": None, "conf": {"all_models": True}},
                auth=auth)
        print(f"Started Airflow run {run_id} for 300 real Ray model fits.", flush=True)
    if not fresh:
        PENDING_RUN.write_text(run_id + "\n", encoding="utf-8")
    tasks, failed = follow_pipeline(auth, run_id)
    if not failed:
        return run_id, tasks
    if not fresh:
        PENDING_RUN.unlink(missing_ok=True)
    if resumed and retry_interrupted:
        print(f"Interrupted Airflow run {run_id} reached failed state; starting a fresh run.",
              flush=True)
        return run_pipeline(auth, retry_interrupted=False)
    states = {row["task_id"]: row["state"] for row in tasks}
    raise RuntimeError(f"Airflow run {run_id} failed: {states}")


def follow_pipeline(auth, run_id, *, seconds=3 * 3600):
    path = f"{DAG}/dagRuns/{quote(run_id, safe='')}"
    previous = None
    unavailable = False
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            run = request("airflow", path, auth=auth, timeout=20)
            task_response = request("airflow", path + "/taskInstances", auth=auth, timeout=20)
        except HTTPError as error:
            if error.code == 401:
                _, auth = retry("Airflow authentication", airflow_credentials)
            elif error.code not in (408, 429) and error.code < 500:
                raise
            task_response = None
        except OSError:
            task_response = None
        if task_response is None:
            if not unavailable:
                print(f"Airflow status temporarily unavailable for {run_id}; reconnecting.", flush=True)
                unavailable = True
            time.sleep(8)
            continue
        unavailable = False
        tasks = task_response["task_instances"]
        states = {row["task_id"]: row["state"] for row in tasks}
        if states != previous:
            print("Airflow  " + " | ".join(f"{task}={state or 'pending'}"
                                          for task, state in states.items()), flush=True)
            previous = states
        if run["state"] == "success" and set(states) == TASKS and all(
            state == "success" for state in states.values()
        ):
            return tasks, False
        if run["state"] == "failed":
            return tasks, True
        time.sleep(8)
    raise RuntimeError(f"Timed out while following {run_id}; Airflow can continue running it.")


def csv_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def publish(source, target):
    temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    temporary.write_bytes(source.read_bytes())
    temporary.replace(target)


def publish_verified_results(record):
    result = Path("results") / record["artifact"]
    write_csv(result / "airflow_task_status.csv", record["task_rows"])
    predictions = csv_rows(result / "all_model_predictions.csv")
    champion = record["champion"]
    champion_predictions = [dict(row, run_id=record["artifact"]) for row in predictions
                            if row["model"] == champion]
    require(len(champion_predictions) == 21600
            and len({(row["sku_id"], row["date"]) for row in champion_predictions}) == 21600,
            "Champion predictions do not contain 216 holdout dates per SKU")
    write_csv(result / "predictions.csv", champion_predictions)
    publish(result / f"{champion}_results.csv", result / "sku_wise_results.csv")
    write_csv(result / "training_summary.csv", [record["summary"]])
    write_csv(result / "pipeline_health.csv",
              [{"service": name, "healthy": True} for name in PORTS])
    (result / "result.txt").write_text(record["report"], encoding="utf-8")
    reports = ("airflow_task_status.csv", "model_training_summary.csv", "model_comparison.csv",
               "sku_wise_model_comparison.csv", "best_model_per_sku.csv", "all_model_predictions.csv",
               "xgboost_results.csv", "prophet_results.csv", "lstm_results.csv",
               "predictions.csv", "sku_wise_results.csv", "model_metrics.csv", "training_summary.csv",
               "pipeline_health.csv", "ray_training_results.csv", "mlflow_runs.csv", "result.txt")
    for name in reports:
        publish(result / name, result.parent / name)


def verify_run(run_id, tasks, grafana_auth):
    artifact = "airflow_" + hashlib.sha256(f"sku_forecasting_pipeline:{run_id}".encode()).hexdigest()[:32]
    result = Path("results") / artifact
    trained = csv_rows(result / "ray_training_results.csv")
    expected = {(family, f"SKU_{sku:03}") for family in FAMILIES for sku in range(1, 101)}
    require(len(trained) == 300 and {(row["model"], row["sku_id"]) for row in trained} == expected
            and all(row["status"] == "success" for row in trained), "Ray did not complete all 300 fits")
    workers = {row["worker_id"] for row in trained if row["worker_id"]}
    events = [(float(row[field]), delta) for row in trained
              for field, delta in (("started_at", 1), ("finished_at", -1))]
    running = peak = 0
    for _, delta in sorted(events):
        running += delta
        peak = max(peak, running)
    expected_nodes = os.environ.get("MLOPS_RAY_EXPECTED_WORKERS")
    nodes = {row["node_id"] for row in trained if row.get("node_id")}
    if expected_nodes is None:
        require(len(workers) >= 2 and peak >= 2, "Ray did not demonstrate parallel worker execution")
    else:
        expected_count = int(expected_nodes)
        require(len(nodes) == max(1, expected_count), "Fits did not reach every configured Ray worker node")
        if expected_count > 1:
            # At least two node IDs must appear in overlapping fit intervals.
            active = set()
            peak_nodes = 0
            node_events = [(float(row[field]), delta, row["node_id"]) for row in trained
                           for field, delta in (("started_at", 1), ("finished_at", -1))]
            for _, delta, node in sorted(node_events):
                if delta > 0:
                    active.add(node)
                else:
                    active.discard(node)
                peak_nodes = max(peak_nodes, len(active))
            require(peak_nodes >= 2, "Ray did not run fits concurrently across worker nodes")
    for family, sku in expected:
        require((result / family / "models" / f"{sku}.{FAMILIES[family]}").stat().st_size > 0,
                f"Model artifact is empty for {family}/{sku}")

    ray_summary = result / "ray_job_summary.json"
    if ray_summary.is_file():
        submission = json.loads(ray_summary.read_text(encoding="utf-8"))["ray_submission_id"]
        job = retry("Ray Dashboard job", lambda: request("ray", f"/api/jobs/{submission}"))
        require(job["status"] == "SUCCEEDED", f"Ray Dashboard reports {submission} as {job['status']}")
        query = urlencode({"filter_keys": "job_id", "filter_predicates": "=",
                           "filter_values": job["job_id"], "limit": "1000"})
        task_names = {f"{family}:{sku}" for family, sku in expected}
        retry("Ray Dashboard fit tasks", lambda: task_names <= {
            task["name"] for task in request("ray", f"/api/v0/tasks?{query}")["data"]["result"]["result"]
            if task["state"] == "FINISHED"
        })
        print(f"Ray Dashboard shows all 300 finished fits for {submission}.", flush=True)

    print("Checking the exact run in MLflow...", flush=True)
    for name, count in (("sku-demand-multi-model-fits", 300), ("sku-demand-multi-model", 3)):
        query = urlencode({"experiment_name": name})
        experiment = retry(f"MLflow experiment {name}", lambda: request(
            "mlflow", f"/api/2.0/mlflow/experiments/get-by-name?{query}", timeout=30))
        tracked = retry(f"MLflow runs for {name}", lambda: request(
            "mlflow", "/api/2.0/mlflow/runs/search", timeout=30, body={
            "experiment_ids": [experiment["experiment"]["experiment_id"]],
            "filter": f"tags.pipeline_run_id = '{artifact}'", "max_results": 1000,
        }))["runs"]
        require(len(tracked) == count and all(row["info"]["status"] == "FINISHED" for row in tracked),
                f"MLflow experiment {name} does not contain {count} finished runs for {artifact}")
        tags = [dict((tag["key"], tag["value"]) for tag in row["data"]["tags"]) for row in tracked]
        if count == 300:
            require({(tag.get("model_family"), tag.get("sku_id")) for tag in tags} == expected,
                    "MLflow fit tags do not cover all 300 model/SKU pairs")
            for row in tracked:
                metrics = {metric["key"]: metric["value"] for metric in row["data"]["metrics"]}
                require(all(math.isfinite(metrics.get(key, math.nan))
                            for key in ("training_seconds", "test_mae", "test_rmse", "test_wape")),
                        f"MLflow fit {row['info']['run_id']} is missing real evaluation metrics")
        else:
            require({tag.get("model_family") for tag in tags} == FAMILIES.keys(),
                    "MLflow is missing a model-family evaluation")

    alias_query = urlencode({
        "name": "sku_demand_forecaster", "alias": "champion",
    })
    alias = retry("MLflow champion alias", lambda: request(
        "mlflow", "/api/2.0/mlflow/registered-models/alias?" + alias_query))["model_version"]
    best = json.loads((result / "best_model.json").read_text(encoding="utf-8"))
    champion_query = urlencode({"run_id": alias["run_id"]})
    champion_run = retry("MLflow champion run", lambda: request(
        "mlflow", "/api/2.0/mlflow/runs/get?" + champion_query))["run"]
    champion_tags = {tag["key"]: tag["value"] for tag in champion_run["data"]["tags"]}
    require(champion_tags.get("pipeline_run_id") == artifact
            and champion_tags.get("model_family") == best["model"], "MLflow champion belongs to another run")

    query = f'mlops_pipeline_healthy * on() mlops_pipeline_run_info{{run_id="{artifact}"}}'
    query_string = urlencode({"query": query})

    def healthy_sample(payload):
        return any(float(sample["value"][1]) == 1 for sample in payload["data"]["result"])

    print("Checking the exact run through Prometheus and Grafana...", flush=True)
    retry("Prometheus exact-run metric", lambda: healthy_sample(
        request("prometheus", "/api/v1/query?" + query_string)), 90)
    dashboard = retry("Grafana dashboard", lambda: request(
        "grafana", "/api/dashboards/uid/local_mlops_overview", auth=grafana_auth))
    require(dashboard["dashboard"]["panels"], "Grafana dashboard has no panels")
    sources = retry("Grafana data sources", lambda: request("grafana", "/api/datasources", auth=grafana_auth))
    source = next(row for row in sources if row["type"] == "prometheus" and row["isDefault"])
    retry("Grafana Prometheus data source", lambda: healthy_sample(request(
        "grafana", f"/api/datasources/proxy/uid/{source['uid']}/api/v1/query?{query_string}",
        auth=grafana_auth)))

    print("Checking the live forecast and frontend...", flush=True)
    forecast = retry("FastAPI champion forecast", lambda: request("api", "/predict", timeout=60, body={
        "sku_id": "SKU_001", "price": 20, "promotion": 0,
        "forecast_date": "2025-12-01", "history": [30] * 14,
    }))
    require(forecast["sku_id"] == "SKU_001" and math.isfinite(forecast["predicted_sales"]),
            "FastAPI did not serve a finite forecast")
    require(frontend_ready(), "The existing frontend stopped responding during training")

    task_rows = [{key: task[key] for key in ("task_id", "state", "start_date", "end_date")}
                 | {"airflow_run_id": run_id} for task in tasks]
    elapsed = (max(datetime.fromisoformat(row["end_date"]) for row in task_rows)
               - min(datetime.fromisoformat(row["start_date"]) for row in task_rows)).total_seconds()
    wall = json.loads((result / "training_wall_time.json").read_text(encoding="utf-8"))["seconds"]
    summary = {
        "run_id": artifact, "trained_skus": 100, "unique_ray_workers": len(workers),
        "peak_concurrent_tasks": peak, "training_wall_seconds": wall,
        "pipeline_seconds": elapsed, "champion_family": best["model"],
    }
    report = (
        f"Airflow DAG run: {run_id}\nPipeline artifact ID: {artifact}\n"
        f"Six Airflow tasks succeeded in {elapsed:.2f} s.\n"
        f"300 fits completed for 100 SKUs across XGBoost, Prophet and LSTM.\n"
        f"Ray training took {wall:.2f} s across {len(workers)} workers, with peak concurrency {peak}.\n"
        f"MLflow recorded 303 finished runs. Champion: {best['model']} v{alias['version']}.\n"
        f"Prometheus and Grafana confirmed this run. FastAPI forecast: {forecast['predicted_sales']:.3f}.\n"
    )
    print("Publishing the verified run through the Airflow container...", flush=True)
    record = {"artifact": artifact, "champion": best["model"], "task_rows": task_rows,
              "summary": summary, "report": report}
    subprocess.run([*COMPOSE, "exec", "-T", "airflow", "python", "-", "publish", json.dumps(record)],
                   input=Path(__file__).read_text(encoding="utf-8"), encoding="utf-8", check=True)
    retry("Frontend published forecasts", lambda: (
        request("launcher", "/api/results")["result"] or {}
    ).get("runId") == artifact, 30)
    print(f"Verified {run_id} [{artifact}]", flush=True)
    print(f"6 Airflow tasks | 300 fits | 100 SKUs per model | {len(workers)} Ray workers | peak {peak} concurrent",
          flush=True)
    print(f"303 finished MLflow runs | champion {best['model']} v{alias['version']} | "
          f"Grafana and Prometheus confirmed this run | FastAPI forecast {forecast['predicted_sales']:.3f}",
          flush=True)


def main():
    action = sys.argv[1]
    if action == "preflight":
        preflight(json.load(sys.stdin))
    elif action == "frontend-port":
        print(frontend_port())
    elif action == "image":
        print(json.load(sys.stdin)["services"][sys.argv[2]]["image"])
    elif action == "frontend-available":
        if not available(port("launcher")):
            retry("Existing frontend", frontend_ready, 25)
    elif action == "frontend-ready":
        require(frontend_ready(), "Frontend assets are unavailable")
    elif action == "publish":
        publish_verified_results(json.loads(sys.argv[2]))
    elif action == "retrain":
        _, airflow_auth = airflow_credentials()
        if len(sys.argv) > 2:
            run_id = sys.argv[2]
            print(f"Following active or completed Airflow run {run_id}", flush=True)
            tasks, failed = follow_pipeline(airflow_auth, run_id)
            require(not failed, f"Airflow run {run_id} failed")
        else:
            run_id, tasks = run_pipeline(airflow_auth, retry_interrupted=False, fresh=True)
        _, grafana_auth = grafana_credentials(reset_grafana=False)
        verify_run(run_id, tasks, grafana_auth)
    elif action == "run":
        checks = {
            "Airflow": airflow_ready,
            "MLflow": lambda: request("mlflow", "/health", raw=True).strip() == b"OK",
            "Ray": ray_ready,
            "Prometheus": prometheus_ready,
            "Grafana": lambda: request("grafana", "/api/health")["database"] == "ok",
            "FastAPI": lambda: request("api", "/health")["status"] == "ok",
            "Frontend": frontend_ready,
        }
        for name, check in checks.items():
            print(f"Checking {name}...", flush=True)
            retry(f"{name} readiness", check)
        airflow_password, grafana_password, airflow_auth, grafana_auth = credentials()
        summary(airflow_password, grafana_password)
        run_id, tasks = run_pipeline(airflow_auth)
        verify_run(run_id, tasks, grafana_auth)
        PENDING_RUN.unlink(missing_ok=True)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, KeyError, ValueError, subprocess.SubprocessError) as error:
        sys.exit(f"ERROR: {error}")
