"""Prepare sales data for one-step-ahead forecasting."""

from pathlib import Path

import pandas as pd

if __package__:
    from .ingest_data import load_sales_data, validate_sales_data
else:
    from ingest_data import load_sales_data, validate_sales_data


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = PROJECT_ROOT / "data" / "sales_data.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed_sales.csv"
FEATURE_COLUMNS = [
    "day_of_week",
    "month",
    "day_of_month",
    "lag_1",
    "lag_7",
    "lag_14",
    "rolling_mean_7",
    "rolling_mean_14",
]


def engineer_features(data):
    """Add calendar, lag, and previous-sales rolling features per SKU."""
    data = data.sort_values(["sku_id", "date"]).copy()
    data["day_of_week"] = data["date"].dt.day_of_week
    data["month"] = data["date"].dt.month
    data["day_of_month"] = data["date"].dt.day

    previous_sales = data.groupby("sku_id")["sales"]
    data["lag_1"] = previous_sales.shift(1)
    data["lag_7"] = previous_sales.shift(7)
    data["lag_14"] = previous_sales.shift(14)
    data["rolling_mean_7"] = previous_sales.transform(
        lambda sales: sales.shift(1).rolling(window=7).mean()
    )
    data["rolling_mean_14"] = previous_sales.transform(
        lambda sales: sales.shift(1).rolling(window=14).mean()
    )

    # Zero is a startup sentinel for rows without enough prior history. It is
    # based on no future observations and keeps every raw observation in its split.
    data[FEATURE_COLUMNS] = data[FEATURE_COLUMNS].fillna(0)
    return data.reset_index(drop=True)


def add_chronological_splits(data):
    """Label every raw observation using exact chronological 70/15/15 boundaries."""
    data = data.sort_values(["sku_id", "date"]).copy()
    data["split"] = ""

    for _, sku_data in data.groupby("sku_id", sort=False):
        row_count = len(sku_data)
        train_end = row_count * 70 // 100
        validation_end = train_end + row_count * 15 // 100

        if train_end == 0 or validation_end == train_end or validation_end == row_count:
            raise ValueError("Each SKU needs enough rows for all three data splits")

        row_indexes = sku_data.index
        data.loc[row_indexes[:train_end], "split"] = "train"
        data.loc[row_indexes[train_end:validation_end], "split"] = "validation"
        data.loc[row_indexes[validation_end:], "split"] = "test"

    return data.reset_index(drop=True)


def preprocess_sales_data(file_path, historical_days=None):
    """Load, validate, engineer features, and split the sales data."""
    data = load_sales_data(file_path)
    validate_sales_data(data, expected_days=historical_days)
    data["sales"] = pd.to_numeric(data["sales"], errors="raise")
    data["price"] = pd.to_numeric(data["price"], errors="raise")
    data = data.sort_values(["sku_id", "date"]).reset_index(drop=True)
    data = add_chronological_splits(data)
    return engineer_features(data)


if __name__ == "__main__":
    processed_data = preprocess_sales_data(INPUT_PATH)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    processed_data.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved {len(processed_data)} processed rows to {OUTPUT_PATH.relative_to(PROJECT_ROOT)}")
