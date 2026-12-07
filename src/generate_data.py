"""Generate a reproducible synthetic retail sales dataset."""

from pathlib import Path
import os

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "sales_data.csv"


def generate_sales_data(days=None):
    """Create reproducible daily sales for exactly 100 SKUs."""
    days = int(os.environ.get("MLOPS_HISTORICAL_DAYS", "720") if days is None else days)
    if days < 90:
        raise ValueError("Historical period must be at least 90 days")
    random_generator = np.random.default_rng(seed=42)
    end_date = pd.Timestamp.today().normalize()
    dates = pd.date_range(end=end_date, periods=days, freq="D")
    day_numbers = np.arange(days)
    weekday_effects = np.array([0.85, 0.90, 0.95, 1.00, 1.10, 1.30, 1.20])
    records = []

    for sku_number in range(1, 101):
        sku_id = f"SKU_{sku_number:03d}"
        base_sales = random_generator.uniform(20, 100)
        base_price = random_generator.uniform(5, 50)
        trend = 1 + (day_numbers / max(days - 1, 1)) * random_generator.uniform(-0.10, 0.20)
        promotion = random_generator.binomial(1, 0.12, size=days)
        price = base_price * random_generator.uniform(0.90, 1.10, size=days)
        price_effect = (base_price / price) ** 0.7
        variation = random_generator.normal(1.0, 0.12, size=days)
        expected_sales = (
            base_sales
            * weekday_effects[dates.day_of_week]
            * trend
            * (1 + 0.25 * promotion)
            * price_effect
            * variation
        )
        sales = np.maximum(0, np.rint(expected_sales)).astype(int)

        records.extend(
            zip(dates, [sku_id] * days, sales, price.round(2), promotion)
        )

    return pd.DataFrame(
        records, columns=["date", "sku_id", "sales", "price", "promotion"]
    )


if __name__ == "__main__":
    sales_data = generate_sales_data()
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    sales_data.to_csv(DATA_PATH, index=False)
    print(f"Generated {len(sales_data)} rows at {DATA_PATH.relative_to(PROJECT_ROOT)}")
