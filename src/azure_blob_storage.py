"""Small Azure Blob Storage helpers using the current user's Azure identity."""

import os
from pathlib import Path
import tempfile


CONTAINER_NAMES = {"datasets", "models", "results"}
PROCESSED_DATA_BLOB = "processed/processed_sales.csv"


def _get_blob_service_client():
    """Create a Blob client only when an Azure operation is requested."""
    account_name = os.environ.get("AZURE_STORAGE_ACCOUNT")
    if not account_name:
        raise ValueError("AZURE_STORAGE_ACCOUNT must be set for Azure storage")

    try:
        from azure.identity import DefaultAzureCredential
        from azure.storage.blob import BlobServiceClient
    except ImportError as error:
        raise RuntimeError(
            "Azure storage requires azure-storage-blob and azure-identity"
        ) from error

    account_url = f"https://{account_name}.blob.core.windows.net"
    return BlobServiceClient(account_url, credential=DefaultAzureCredential())


def upload_file(local_path, container_name, blob_name=None, overwrite=True):
    """Upload a local file to a named project container."""
    if container_name not in CONTAINER_NAMES:
        raise ValueError(f"Unsupported container: {container_name}")
    local_path = Path(local_path)
    if not local_path.is_file():
        raise FileNotFoundError(f"File does not exist: {local_path}")

    blob_name = blob_name or local_path.name
    blob_client = _get_blob_service_client().get_blob_client(
        container=container_name, blob=blob_name
    )
    with local_path.open("rb") as file_data:
        blob_client.upload_blob(file_data, overwrite=overwrite)
    return blob_name


def download_file(container_name, blob_name, local_path):
    """Download a blob to a local file and return its path."""
    if container_name not in CONTAINER_NAMES:
        raise ValueError(f"Unsupported container: {container_name}")
    local_path = Path(local_path)
    local_path.parent.mkdir(parents=True, exist_ok=True)
    blob_client = _get_blob_service_client().get_blob_client(
        container=container_name, blob=blob_name
    )
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=local_path.parent, prefix=f".{local_path.name}.", suffix=".tmp", delete=False
        ) as file_data:
            temporary_path = Path(file_data.name)
            blob_client.download_blob().readinto(file_data)
        temporary_path.replace(local_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return local_path


def list_blobs(container_name, name_starts_with=None):
    """Return blob names from a project container."""
    if container_name not in CONTAINER_NAMES:
        raise ValueError(f"Unsupported container: {container_name}")
    container_client = _get_blob_service_client().get_container_client(container_name)
    return [
        blob.name
        for blob in container_client.list_blobs(name_starts_with=name_starts_with)
    ]


def blob_exists(container_name, blob_name):
    """Return whether the named blob exists."""
    if container_name not in CONTAINER_NAMES:
        raise ValueError(f"Unsupported container: {container_name}")
    blob_client = _get_blob_service_client().get_blob_client(
        container=container_name, blob=blob_name
    )
    return blob_client.exists()


def upload_existing_datasets(project_root=None):
    """Upload available raw and processed forecasting CSV files."""
    project_root = Path(project_root or Path(__file__).resolve().parents[1])
    uploaded = []
    for filename in ("sales_data.csv", "processed_sales.csv"):
        local_path = project_root / "data" / filename
        if local_path.is_file():
            blob_name = (
                PROCESSED_DATA_BLOB if filename == "processed_sales.csv" else filename
            )
            upload_file(local_path, "datasets", blob_name)
            uploaded.append(filename)
    if not uploaded:
        raise FileNotFoundError("No sales forecasting CSV files were found in data/")
    return uploaded


if __name__ == "__main__":
    uploaded_files = upload_existing_datasets()
    print(f"Uploaded datasets: {', '.join(uploaded_files)}")
