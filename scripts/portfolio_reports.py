"""Export observed per-prediction results and JUnit test outcomes to CSV."""
import argparse
import csv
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--junit", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    export_predictions(args.run, args.output / "portfolio_test_predictions.csv")
    export_tests(args.junit, args.output / "portfolio_test_results.csv")


if __name__ == "__main__":
    main()
