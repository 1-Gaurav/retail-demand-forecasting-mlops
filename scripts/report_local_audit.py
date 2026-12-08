"""Turn local test execution and HTTP observations into audit reports."""
import base64
import csv
from concurrent.futures import ThreadPoolExecutor
import html
import json
import re
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"
STATUS_NAMES = ("Passed", "Failed", "Skipped", "Errors", "XFailed", "XPassed")
CHECKS = {
    "React launcher": (4173, "/", None),
    "Airflow": (8080, "/api/v2/monitor/health", "airflow"),
    "MLflow": (5000, "/health", None),
    "Ray": (8265, "/api/v0/nodes", "ray"),
    "Prometheus": (9090, "/api/v1/targets", "prometheus"),
    "Grafana": (3000, "/api/health", "grafana"),
    "FastAPI": (8000, "/health", "api"),
}


def write_csv(name, columns, rows):
    with (RESULTS / name).open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(columns.split(","))
        writer.writerows(rows)


def read_tests(suite, path):
    source = path.read_text(encoding="utf-8")
    root = ET.fromstring(source)
    counts = dict.fromkeys(STATUS_NAMES, 0)
    details = []
    for case in root.iter("testcase"):
        status, reason = "Passed", ""
        for tag, outcome in (("error", "Errors"), ("failure", "Failed"), ("skipped", "Skipped")):
            entry = case.find(tag)
            if entry is not None:
                status = outcome
                reason = entry.text or entry.get("message", "")
                if entry.get("type") == "pytest.xfail":
                    status = "XFailed"
                if reason.startswith("[XPASS"):
                    status = "XPassed"
                break
        counts[status] += 1
        name = case.get("name", "")
        module = case.get("file") or case.get("classname", "")
        details.append([f"{module}::{name}", name, module, suite, status,
                        case.get("time", ""), reason if status in ("Failed", "Errors", "XPassed") else "",
                        reason if status in ("Skipped", "XFailed") else ""])
    duration = root.get("time") or (root.find("testsuite").get("time") if root.find("testsuite") is not None else None)
    if duration is None:
        elapsed = re.search(r"<!-- duration_ms ([\d.]+) -->", source)
        duration = float(elapsed[1]) / 1000 if elapsed else None
    executed = sum(counts[key] for key in ("Passed", "Failed", "Errors", "XPassed"))
    percentage = round(counts["Passed"] * 100 / executed, 2) if executed else ""
    status = "FAIL" if any(counts[key] for key in ("Failed", "Errors", "XPassed")) else "PASS" if executed else "NO TESTS"
    return [suite, len(details), *counts.values(), percentage, duration, status], details


def verify_payload(kind, data):
    if kind == "airflow":
        return all(data.get(key, {}).get("status") == "healthy"
                   for key in ("scheduler", "dag_processor", "metadatabase", "triggerer"))
    if kind == "api":
        return data.get("status") == "ok"
    if kind == "ray":
        return any(node.get("state") == "ALIVE" and node.get("is_head_node")
                   for node in data["data"]["result"]["result"])
    if kind == "prometheus":
        targets = data["data"]["activeTargets"]
        jobs = {target["labels"]["job"] for target in targets if target["health"] == "up"}
        return {"mlops-api", "ray", "prometheus"} <= jobs
    return data.get("database") == "ok"


def probe_services():
    rows = []
    for component, (port, endpoint, kind) in CHECKS.items():
        url = f"http://127.0.0.1:{port}{endpoint}"
        started = time.monotonic()
        try:
            with urllib.request.urlopen(url, timeout=5) as response:
                healthy = response.status == 200 and (not kind or verify_payload(kind, json.load(response)))
                actual = f"HTTP {response.status}" if healthy else f"HTTP {response.status}, readiness check failed"
        except (OSError, ValueError, KeyError, TypeError) as error:
            healthy, actual = False, str(error)
        rows.append([component, url, "HTTP readiness", actual, "PASS" if healthy else "FAIL",
                     round(time.monotonic() - started, 3)])
    return rows


def table(columns, rows):
    headers = "".join(f"<th>{html.escape(column)}</th>" for column in columns.split(","))
    cells = ["<tr>" + "".join(f"<td>{html.escape(str(value))}</td>" for value in row) + "</tr>"
             for row in rows]
    return f"<table><thead><tr>{headers}</tr></thead><tbody>{''.join(cells)}</tbody></table>"


def main():
    summaries, cases = [], []
    for suite, filename in (("pytest", "junit-python.xml"), ("Node launcher", "junit-launcher.xml")):
        summary, details = read_tests(suite, RESULTS / filename)
        summaries.append(summary)
        cases.extend(details)
    services = probe_services()
    checks = [
        ("FastAPI", "Predict SKU_001 using the persisted model", "/predict", 8000,
         {"sku_id": "SKU_001", "price": 10, "promotion": 0, "forecast_date": "2026-12-07", "history": [60] * 14},
         lambda data: f"{data['model']} predicted {float(data['predicted_sales']):.4f} units"),
        ("Grafana", "Read the provisioned dashboard", "/api/dashboards/uid/local_mlops_overview", 3000, None,
         lambda data: f"{len(data['dashboard']['panels'])} configured panels"),
        ("MLflow", "Read registered models", "/api/2.0/mlflow/registered-models/search", 5000, None,
         lambda data: f"{len(data.get('registered_models', []))} registered models"),
    ]
    env_file = RESULTS.parent / ".env.local"
    grafana_password = None
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8-sig").splitlines():
            if line.startswith("GRAFANA_ADMIN_PASSWORD="):
                grafana_password = line.partition("=")[2].strip().strip("'\"")
                break
    def check_function(check):
        component, description, route, port, payload, describe = check
        started = time.monotonic()
        headers = {"Content-Type": "application/json"} if payload else {}
        if component == "Grafana" and grafana_password:
            encoded = base64.b64encode(f"admin:{grafana_password}".encode()).decode()
            headers["Authorization"] = f"Basic {encoded}"
        request = urllib.request.Request(f"http://127.0.0.1:{port}{route}",
            data=json.dumps(payload).encode() if payload else None,
            headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                actual = describe(json.load(response))
            status = "PASS"
        except (OSError, ValueError, KeyError, TypeError) as error:
            actual, status = str(error), "FAIL"
        return [component, description, "Read valid live data", actual, status,
                round(time.monotonic() - started, 3)]

    with ThreadPoolExecutor(max_workers=3) as executor:
        functional = list(executor.map(check_function, checks))
    summary_columns = "Test_Suite,Total_Tests,Passed,Failed,Skipped,Errors,XFailed,XPassed,Pass_Percentage,Duration_Seconds,Status"
    case_columns = "Test_ID,Test_Name,Module,Category,Status,Duration_Seconds,Failure_Reason,Skip_Reason"
    integration_columns = "Component,Test_Description,Expected_Result,Actual_Result,Status,Duration_Seconds"
    write_csv("test_summary.csv", summary_columns, summaries)
    write_csv("test_case_details.csv", case_columns, cases)
    write_csv("failed_tests.csv", "Test_Name,Module,Error_Message,Root_Cause,Fix_Applied,Retest_Status",
              [[name, module, reason, "", "", "Open"] for _, name, module, _, status, _, reason, _ in cases
               if status in ("Failed", "Errors", "XPassed")])
    write_csv("integration_test_results.csv", integration_columns, services + functional)
    write_csv("service_health.csv", integration_columns, services[1:])
    explanation = "Pass percentage uses passed divided by passed, failed, errors and unexpected passes. Skips and expected failures are excluded."
    report = ("<!doctype html><meta charset='utf-8'><title>Sigmoid test report</title>"
              "<style>body{font:15px system-ui;margin:2rem}table{border-collapse:collapse}"
              "td,th{border:1px solid #ddd;padding:.4rem;text-align:left}td{white-space:pre-wrap}</style>"
              f"<h1>Sigmoid test report</h1><p>{explanation}</p>"
              f"<h2>Suite results</h2>{table(summary_columns, summaries)}"
              f"<h2>HTTP checks</h2>{table(integration_columns, services + functional)}"
              f"<h2>Test cases</h2>{table(case_columns, cases)}")
    (RESULTS / "test_report.html").write_text(report, encoding="utf-8")
    historical_report = (RESULTS / "result.txt").read_text(encoding="utf-8")
    final_rows = [["Current acceptance", "INCOMPLETE"],
                  ["Historical evidence", "XGBoost only. See the saved Airflow execution below."],
                  *[[row[0], f"{row[4]} - {row[3]}"] for row in services + functional]]
    write_csv("final_result.csv", "Component,Outcome", final_rows)
    final_report = ("<!doctype html><meta charset='utf-8'><title>Sigmoid MLOps audit</title>"
                    "<h1>Sigmoid MLOps local audit</h1>"
                    "<p>The saved XGBoost run measured forecast error against actual demand across 100 SKUs. "
                    "The three-model comparison is incomplete, so an overall winner has yet to be established.</p>"
                    f"<h2>Live checks</h2>{table('Component,Outcome', final_rows)}"
                    f"<h2>Tests</h2><p>{explanation}</p>{table(summary_columns, summaries)}"
                    "<p><a href='test_report.html'>Read individual test results</a></p>"
                    f"<h2>Saved XGBoost run</h2><pre>{html.escape(historical_report)}</pre>")
    (RESULTS / "final_report.html").write_text(final_report, encoding="utf-8")


if __name__ == "__main__":
    main()
