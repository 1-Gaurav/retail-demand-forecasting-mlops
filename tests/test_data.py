"""Tests for sales data generation and ingestion."""

import pandas as pd
import pytest

from src.generate_data import generate_sales_data
from src.ingest_data import load_sales_data, validate_sales_data


@pytest.fixture(scope="module")
def sales_data():
    return generate_sales_data(days=720)


def test_dataset_has_72000_rows(sales_data):
    assert len(sales_data) == 72000


def test_dataset_has_100_skus(sales_data):
    assert sales_data["sku_id"].nunique() == 100


def test_each_sku_has_720_records(sales_data):
    assert sales_data.groupby("sku_id").size().eq(720).all()


def test_default_historical_period_is_720(monkeypatch):
    monkeypatch.delenv("MLOPS_HISTORICAL_DAYS", raising=False)
    assert len(generate_sales_data()) == 72000


def test_historical_days_can_be_configured():
    data = generate_sales_data(days=120)
    assert len(data) == 12000
    assert data.groupby("sku_id").size().eq(120).all()
    validate_sales_data(data, expected_days=120)


def test_required_columns_exist(sales_data):
    assert list(sales_data.columns) == ["date", "sku_id", "sales", "price", "promotion"]


def test_dataset_has_no_missing_values(sales_data):
    assert not sales_data.isna().any().any()


def test_dataset_has_no_duplicate_sku_dates(sales_data):
    assert not sales_data.duplicated(["sku_id", "date"]).any()


def test_sales_are_non_negative_integers(sales_data):
    assert (sales_data["sales"] >= 0).all()
    assert pd.api.types.is_integer_dtype(sales_data["sales"])


def test_prices_are_positive(sales_data):
    assert (sales_data["price"] > 0).all()


def test_promotions_are_binary(sales_data):
    assert set(sales_data["promotion"].unique()) <= {0, 1}


def test_invalid_sales_data_raises_value_error(sales_data):
    invalid_data = sales_data.copy()
    invalid_data.loc[0, "sales"] = -1

    with pytest.raises(ValueError, match="Sales values must be non-negative integers"):
        validate_sales_data(invalid_data, expected_days=720)


def test_csv_loading_converts_dates(tmp_path, sales_data):
    csv_path = tmp_path / "sales.csv"
    sales_data.to_csv(csv_path, index=False)

    loaded_data = load_sales_data(csv_path)

    assert pd.api.types.is_datetime64_any_dtype(loaded_data["date"])
    assert len(loaded_data) == len(sales_data)


def test_generation_is_reproducible():
    first_data = generate_sales_data()
    second_data = generate_sales_data()

    pd.testing.assert_frame_equal(first_data, second_data)


def test_validator_accepts_generated_data(sales_data):
    validate_sales_data(sales_data, expected_days=720)
