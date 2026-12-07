"""Load and validate the retail sales CSV dataset."""

from pathlib import Path
import os

import pandas as pd


REQUIRED_COLUMNS = ["date", "sku_id", "sales", "price", "promotion"]


def load_sales_data(file_path):
    """Read a sales CSV and convert its date column to datetime."""
    data = pd.read_csv(Path(file_path))
    if "date" in data.columns:
        data["date"] = pd.to_datetime(data["date"], errors="raise")
    return data


def validate_sales_data(data, expected_days=None):
    """Check that the sales data matches the expected dataset rules."""
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in data.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")
    if data.empty:
        raise ValueError("Sales dataset must not be empty")
    if data[REQUIRED_COLUMNS].isna().any().any():
        raise ValueError("Sales dataset must not contain missing values")

    if data.duplicated(subset=["sku_id", "date"]).any():
        raise ValueError("Sales dataset contains duplicate SKU/date combinations")

    sales = pd.to_numeric(data["sales"], errors="coerce")
    if sales.isna().any() or (sales < 0).any() or (sales % 1 != 0).any():
        raise ValueError("Sales values must be non-negative integers")

    prices = pd.to_numeric(data["price"], errors="coerce")
    if prices.isna().any() or (prices <= 0).any():
        raise ValueError("Prices must be positive numbers")

    if not data["promotion"].isin([0, 1]).all():
        raise ValueError("Promotion values must be either 0 or 1")

    sku_counts = data.groupby("sku_id").size()
    if len(sku_counts) != 100:
        raise ValueError("Sales dataset must contain exactly 100 unique SKUs")
    expected_days = int(os.environ.get("MLOPS_HISTORICAL_DAYS", "720") if expected_days is None else expected_days)
    if not sku_counts.eq(expected_days).all():
        raise ValueError(f"Each SKU must have exactly {expected_days} records")

    date_ranges = data.groupby("sku_id")["date"].agg(["min", "max"])
    if date_ranges["min"].nunique() != 1 or date_ranges["max"].nunique() != 1:
        raise ValueError("All SKUs must share the same date range")

    for sku_id, sku_data in data.groupby("sku_id"):
        sku_dates = pd.DatetimeIndex(sku_data["date"].sort_values())
        expected_dates = pd.date_range(start=sku_dates[0], periods=expected_days, freq="D")
        if not sku_dates.is_unique or not sku_dates.equals(expected_dates):
            raise ValueError(f"Dates for {sku_id} must be {expected_days} consecutive days")


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]
    sales_data = load_sales_data(project_root / "data" / "sales_data.csv")
    validate_sales_data(sales_data)
    print(f"Sales dataset is valid: {len(sales_data)} records")
