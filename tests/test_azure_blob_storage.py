"""Azure Blob Storage behavior tested with clients replaced by mocks."""

from unittest.mock import Mock

import pytest

from src import azure_blob_storage
from scripts import check_airflow_blob


def test_upload_file_sends_file_to_container(monkeypatch, tmp_path):
    local_file = tmp_path / "metrics.csv"
    local_file.write_text("sku_id,mae\nSKU_001,1.2\n", encoding="utf-8")
    blob_client = Mock()
    service_client = Mock()
    service_client.get_blob_client.return_value = blob_client
    monkeypatch.setattr(azure_blob_storage, "_get_blob_service_client", lambda: service_client)

    result = azure_blob_storage.upload_file(local_file, "results")

    assert result == "metrics.csv"
    service_client.get_blob_client.assert_called_once_with(
        container="results", blob="metrics.csv"
    )
    blob_client.upload_blob.assert_called_once()
    assert blob_client.upload_blob.call_args.kwargs["overwrite"] is True


def test_download_file_writes_blob_contents(monkeypatch, tmp_path):
    blob_client = Mock()
    blob_client.download_blob.return_value.readinto.side_effect = lambda stream: stream.write(b"date,sales\n")
    service_client = Mock()
    service_client.get_blob_client.return_value = blob_client
    monkeypatch.setattr(azure_blob_storage, "_get_blob_service_client", lambda: service_client)
    local_file = tmp_path / "data" / "sales.csv"

    result = azure_blob_storage.download_file("datasets", "sales.csv", local_file)

    assert result == local_file
    assert local_file.read_bytes() == b"date,sales\n"


def test_list_blobs_returns_blob_names(monkeypatch):
    container_client = Mock()
    container_client.list_blobs.return_value = [Mock(name="sku1.joblib"), Mock(name="sku2.joblib")]
    container_client.list_blobs.return_value[0].name = "sku1.joblib"
    container_client.list_blobs.return_value[1].name = "sku2.joblib"
    service_client = Mock()
    service_client.get_container_client.return_value = container_client
    monkeypatch.setattr(azure_blob_storage, "_get_blob_service_client", lambda: service_client)

    assert azure_blob_storage.list_blobs("models", "parallel/") == [
        "sku1.joblib",
        "sku2.joblib",
    ]
    container_client.list_blobs.assert_called_once_with(name_starts_with="parallel/")


def test_blob_exists_checks_blob_client(monkeypatch):
    blob_client = Mock()
    blob_client.exists.return_value = True
    service_client = Mock()
    service_client.get_blob_client.return_value = blob_client
    monkeypatch.setattr(azure_blob_storage, "_get_blob_service_client", lambda: service_client)

    assert azure_blob_storage.blob_exists("datasets", "processed_sales.csv")


def test_upload_existing_datasets_uploads_raw_and_processed_files(monkeypatch, tmp_path):
    data_directory = tmp_path / "data"
    data_directory.mkdir()
    for filename in ("sales_data.csv", "processed_sales.csv"):
        (data_directory / filename).write_text("dataset", encoding="utf-8")
    upload_file = Mock()
    monkeypatch.setattr(azure_blob_storage, "upload_file", upload_file)

    uploaded = azure_blob_storage.upload_existing_datasets(tmp_path)

    assert uploaded == ["sales_data.csv", "processed_sales.csv"]
    assert upload_file.call_count == 2
    assert all(call.args[1] == "datasets" for call in upload_file.call_args_list)
    assert upload_file.call_args_list[1].args[2] == "processed/processed_sales.csv"


def test_storage_helpers_reject_unknown_container(tmp_path):
    with pytest.raises(ValueError, match="Unsupported container"):
        azure_blob_storage.upload_file(tmp_path / "missing", "unknown")


@pytest.mark.parametrize("existing", [True, False])
def test_failed_download_preserves_destination_and_cleans_temporary_file(monkeypatch, tmp_path, existing):
    destination = tmp_path / "sales.csv"
    if existing:
        destination.write_bytes(b"original dataset")
    def fail_after_partial_write(stream):
        stream.write(b"partial")
        raise RuntimeError("transfer failed")
    blob = Mock()
    blob.download_blob.return_value.readinto.side_effect = fail_after_partial_write
    client = Mock()
    client.get_blob_client.return_value = blob
    monkeypatch.setattr(azure_blob_storage, "_get_blob_service_client", lambda: client)
    with pytest.raises(RuntimeError, match="transfer failed"):
        azure_blob_storage.download_file("datasets", "sales.csv", destination)
    if existing:
        assert destination.read_bytes() == b"original dataset"
    else:
        assert not destination.exists()
    assert list(tmp_path.glob("*.tmp")) == []


def test_download_replaces_destination_only_after_transfer(monkeypatch, tmp_path):
    destination = tmp_path / "sales.csv"
    destination.write_bytes(b"original")
    def transfer(stream):
        stream.write(b"replacement")
        assert destination.read_bytes() == b"original"
    blob = Mock()
    blob.download_blob.return_value.readinto.side_effect = transfer
    client = Mock()
    client.get_blob_client.return_value = blob
    monkeypatch.setattr(azure_blob_storage, "_get_blob_service_client", lambda: client)
    azure_blob_storage.download_file("datasets", "sales.csv", destination)
    assert destination.read_bytes() == b"replacement"
    assert list(tmp_path.glob("*.tmp")) == []


def test_upload_can_refuse_overwrite(monkeypatch, tmp_path):
    source = tmp_path / "model.joblib"
    source.write_bytes(b"model")
    client = Mock()
    monkeypatch.setattr(azure_blob_storage, "_get_blob_service_client", lambda: client)
    azure_blob_storage.upload_file(source, "models", "run/model.joblib", overwrite=False)
    assert client.get_blob_client.return_value.upload_blob.call_args.kwargs["overwrite"] is False



def test_failed_replacement_preserves_destination(monkeypatch, tmp_path):
    from pathlib import Path
    destination = tmp_path / "sales.csv"
    destination.write_bytes(b"original")
    client = Mock()
    client.get_blob_client.return_value.download_blob.return_value.readinto.side_effect = lambda stream: stream.write(b"new")
    monkeypatch.setattr(azure_blob_storage, "_get_blob_service_client", lambda: client)
    def fail_replace(self, target):
        raise OSError("replacement failed")
    monkeypatch.setattr(Path, "replace", fail_replace)
    with pytest.raises(OSError, match="replacement failed"):
        azure_blob_storage.download_file("datasets", "sales.csv", destination)
    assert destination.read_bytes() == b"original"
    assert list(tmp_path.glob("*.tmp")) == []


@pytest.mark.parametrize("listed,size,payload,passes", [
    (True, 100, b"d", True),
    (False, 100, b"d", False),
    (True, 0, b"", False),
    (True, 100, b"", False),
])
def test_airflow_blob_check_requires_listing_and_readable_nonempty_dataset(
    monkeypatch, listed, size, payload, passes,
):
    listing = Mock(return_value=[azure_blob_storage.PROCESSED_DATA_BLOB] if listed else [])
    monkeypatch.setattr(check_airflow_blob, "list_blobs", listing)
    service = Mock()
    context = Mock()
    context.__enter__ = Mock(return_value=service)
    context.__exit__ = Mock(return_value=False)
    monkeypatch.setattr(check_airflow_blob, "_get_blob_service_client", lambda: context)
    blob = service.get_blob_client.return_value
    blob.get_blob_properties.return_value.size = size
    blob.download_blob.return_value.readall.return_value = payload
    if passes:
        assert check_airflow_blob.check_blob_access() == {
            "listing": "passed", "processed_dataset_read": "passed",
        }
        blob.download_blob.assert_called_once_with(offset=0, length=1)
    else:
        with pytest.raises(ValueError):
            check_airflow_blob.check_blob_access()
    listing.assert_called_once_with(
        "datasets", name_starts_with=azure_blob_storage.PROCESSED_DATA_BLOB,
    )
    blob.upload_blob.assert_not_called()
    blob.delete_blob.assert_not_called()
