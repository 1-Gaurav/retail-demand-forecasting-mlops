"""Export observed per-prediction results and JUnit test outcomes to CSV."""
import argparse
import csv
from datetime import datetime
from math import fsum, sqrt
from pathlib import Path
from xml.etree import ElementTree


def read_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def export_predictions(run, output):
    metrics = {(row["sku_id"], row["model"]): row
               for row in read_rows(run / "sku_wise_model_comparison.csv")}
    rows = []
    for row in read_rows(run / "all_model_predictions.csv"):
        if row["split"] != "test":
            continue
        score = metrics[row["sku_id"], row["model"]]
        rows.append({
            "sku_id": row["sku_id"], "model": row["model"], "prediction_date": row["date"],
            "actual_demand": row["actual"], "predicted_demand": row["predicted"],
            "absolute_error": row["absolute_error"],
            "percentage_error": row["percentage_error"] if float(row["actual"]) != 0 else "",
            **{name: score[name] for name in ("mae", "rmse", "mape", "training_seconds")},
        })
    if not rows:
        raise ValueError("The run has no held-out predictions")
    write_rows(output, list(rows[0]), rows)
    return rows


def export_tests(inputs, output):
    rows = []
    for path in inputs:
        for case in ElementTree.parse(path).iter("testcase"):
            outcomes = {name: case.find(name) for name in ("failure", "skipped", "error")}
            reason = next((item.get("message") or item.text for item in outcomes.values()
                           if item is not None), "")
            rows.append({
                "test_name": f'{case.get("classname", "")}::{case.get("name", "")}',
                "category": path.stem, "passed": int(all(item is None for item in outcomes.values())),
                "failed": int(outcomes["failure"] is not None), "skipped": int(outcomes["skipped"] is not None),
                "errors": int(outcomes["error"] is not None), "duration_seconds": case.get("time", ""),
                "failure_reason": reason or "",
            })
    if not rows:
        raise ValueError("No JUnit test cases found")
    write_rows(output, list(rows[0]), rows)


def export_validation(run, inputs, health, output, current_status=None):
    """Export validation evidence from an observed run and its test reports."""
    output.mkdir(parents=True, exist_ok=True)
    predictions = export_predictions(run, output / "model_comparison.csv")
    summary = []
    for family in read_rows(run / "model_comparison.csv"):
        rows = [row for row in predictions if row["model"] == family["model"]]
        errors = [abs(float(row["actual_demand"]) - float(row["predicted_demand"])) for row in rows]
        actual = [abs(float(row["actual_demand"])) for row in rows]
        percentages = [error / demand for error, demand in zip(errors, actual) if demand]
        total = fsum(actual)
        summary.append({
            "model": family["model"], "skus": len({row["sku_id"] for row in rows}),
            "holdout_rows": len(rows), "mae": fsum(errors) / len(rows),
            "rmse": sqrt(fsum(error ** 2 for error in errors) / len(rows)),
            "mape": 100 * fsum(percentages) / len(percentages) if percentages else "",
            "wape": 100 * fsum(errors) / total if total else "",
            "zero_actual_rows": actual.count(0), "validation_wape": family["validation_wape"],
            "training_seconds": family["training_seconds"],
        })
    best = min((row for row in summary if row["wape"] != ""), key=lambda row: row["wape"])["model"]
    for row in summary:
        row["best_holdout_wape"] = row["model"] == best
    write_rows(output / "model_summary.csv", list(summary[0]), summary)

    tasks = read_rows(run / "airflow_task_status.csv")
    for task in tasks:
        start, end = (task[key] for key in ("start_date", "end_date"))
        task["execution_time"] = (
            (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds()
            if start and end else ""
        )
        task["evidence"] = "Completed Airflow task history"
    fields = [*tasks[0], "failure_reason"]
    if current_status:
        for task in read_rows(current_status):
            tasks.append({
                "task_id": task["task_id"], "state": task["state"],
                "airflow_run_id": task["airflow_run_id"], "execution_time": task.get("duration", ""),
                "evidence": "Current persisted stage status",
                "failure_reason": task.get("error", ""),
            })
    write_rows(output / "pipeline_execution_report.csv", fields, tasks)
    with health.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        write_rows(output / "infrastructure_health.csv", reader.fieldnames, reader)

    cases = {}
    for path in inputs:
        for case in ElementTree.parse(path).iter("testcase"):
            status, reason = "passed", ""
            for outcome in ("failure", "error", "skipped"):
                detail = case.find(outcome)
                if detail is not None:
                    status = {"failure": "failed", "error": "error", "skipped": "skipped"}[outcome]
                    reason = detail.get("message") or detail.text or ""
                    break
            component = case.get("classname", path.stem)
            test_name = f"{component}::{case.get('name', '')}"
            cases[test_name] = {
                "test_name": test_name,
                "component": component, "status": status, "failure_reason": reason,
                "fix_applied": (
                    "Build an isolated input fixture when the project CSV is absent"
                    if case.get("name") == "test_preprocessing_does_not_change_project_source_csv"
                    else ""
                ),
                "execution_time": case.get("time", ""),
            }
    if not cases:
        raise ValueError("No JUnit test cases found")
    write_rows(output / "test_report.csv", list(next(iter(cases.values()))), cases.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--junit", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--health", type=Path, help="Current observed service health CSV for final validation exports")
    parser.add_argument("--current-status", type=Path, help="Optional persisted stage CSV for a separate current run")
    args = parser.parse_args()
    if args.health:
        export_validation(args.run, args.junit, args.health, args.output, args.current_status)
        return
    export_predictions(args.run, args.output / "portfolio_test_predictions.csv")
    export_tests(args.junit, args.output / "portfolio_test_results.csv")


if __name__ == "__main__":
    main()
