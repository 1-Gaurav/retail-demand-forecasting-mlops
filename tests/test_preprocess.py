"""Tests for sales preprocessing, features, and time-based splits."""

import pytest

from src.generate_data import DATA_PATH, generate_sales_data
from src.preprocess_data import FEATURE_COLUMNS, preprocess_sales_data


@pytest.fixture(scope="module")
def processed_data(tmp_path_factory):
    temporary_directory = tmp_path_factory.mktemp("preprocessing")
    input_path = temporary_directory / "sales_data.csv"
    generate_sales_data(days=720).to_csv(input_path, index=False)
    return preprocess_sales_data(input_path, historical_days=720)


def test_expected_features_are_generated(processed_data):
    expected_columns = {
        "day_of_week",
        "month",
        "day_of_month",
        "lag_1",
        "lag_7",
        "lag_14",
        "rolling_mean_7",
        "rolling_mean_14",
    }
    assert expected_columns.issubset(processed_data.columns)


def test_calendar_features_match_the_date(processed_data):
    first_row = processed_data.iloc[0]

    assert first_row["day_of_week"] == first_row["date"].day_of_week
    assert first_row["month"] == first_row["date"].month
    assert first_row["day_of_month"] == first_row["date"].day


def test_lag_features_match_previous_sales(processed_data):
    sku_data = processed_data[processed_data["sku_id"] == "SKU_001"].reset_index(drop=True)
    row_number = 20

    assert sku_data.loc[row_number, "lag_1"] == sku_data.loc[row_number - 1, "sales"]
    assert sku_data.loc[row_number, "lag_7"] == sku_data.loc[row_number - 7, "sales"]
    assert sku_data.loc[row_number, "lag_14"] == sku_data.loc[row_number - 14, "sales"]


def test_rolling_averages_exclude_current_sales(processed_data):
    sku_data = processed_data[processed_data["sku_id"] == "SKU_001"].reset_index(drop=True)
    row_number = 20
    previous_sales = sku_data.loc[row_number - 7 : row_number - 1, "sales"]
    previous_sales_14 = sku_data.loc[row_number - 14 : row_number - 1, "sales"]

    assert sku_data.loc[row_number, "rolling_mean_7"] == pytest.approx(
        previous_sales.mean()
    )
    assert sku_data.loc[row_number, "rolling_mean_14"] == pytest.approx(
        previous_sales_14.mean()
    )


def test_features_do_not_mix_skus(processed_data):
    sku_data = processed_data[processed_data["sku_id"] == "SKU_002"].reset_index(drop=True)
    row_number = 20

    assert sku_data.loc[row_number, "lag_1"] == sku_data.loc[row_number - 1, "sales"]


def test_dates_are_chronologically_ordered(processed_data):
    for _, sku_data in processed_data.groupby("sku_id"):
        assert sku_data["date"].is_monotonic_increasing


def test_splits_do_not_overlap_and_are_in_time_order(processed_data):
    assert set(processed_data["split"]) == {"train", "validation", "test"}
    for _, sku_data in processed_data.groupby("sku_id"):
        split_dates = {
            split: sku_data.loc[sku_data["split"] == split, "date"]
            for split in ("train", "validation", "test")
        }
        assert split_dates["train"].max() < split_dates["validation"].min()
        assert split_dates["validation"].max() < split_dates["test"].min()
        assert all(not dates.empty for dates in split_dates.values())


def test_engineered_features_have_no_missing_values(processed_data):
    assert not processed_data[FEATURE_COLUMNS].isna().any().any()


def test_original_dataset_is_not_modified(tmp_path):
    input_path = tmp_path / "sales_data.csv"
    original_data = generate_sales_data()
    original_data.to_csv(input_path, index=False)
    original_contents = input_path.read_bytes()

    preprocess_sales_data(input_path)

    assert input_path.read_bytes() == original_contents


def test_preprocessing_does_not_change_project_source_csv(tmp_path):
    source = DATA_PATH
    if not source.is_file():
        source = tmp_path / DATA_PATH.relative_to(DATA_PATH.parents[1])
        source.parent.mkdir()
        generate_sales_data().to_csv(source, index=False)
    original_contents = source.read_bytes()

    preprocess_sales_data(source)

    assert source.read_bytes() == original_contents


def test_each_sku_has_train_validation_and_test_rows(processed_data):
    split_counts = processed_data.groupby("sku_id")["split"].nunique()
    assert split_counts.eq(3).all()


def test_exact_chronological_split_record_counts(processed_data):
    assert len(processed_data) == 72000
    counts = processed_data["split"].value_counts().to_dict()
    assert counts == {"train": 50400, "validation": 10800, "test": 10800}
    assert processed_data.groupby("sku_id")["split"].value_counts().unstack().eq(
        {"train": 504, "validation": 108, "test": 108}
    ).all().all()
