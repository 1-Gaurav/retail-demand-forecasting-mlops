"""Check existing dataset access without uploading, changing, or printing Blob data."""

import json
import logging
import sys

from src.azure_blob_storage import (
    PROCESSED_DATA_BLOB,
    _get_blob_service_client,
    list_blobs,
)


def check_blob_access():
    names = list_blobs("datasets", name_starts_with=PROCESSED_DATA_BLOB)
    if PROCESSED_DATA_BLOB not in names:
        raise ValueError("The processed dataset was not listed")
    with _get_blob_service_client() as service:
        blob = service.get_blob_client("datasets", PROCESSED_DATA_BLOB)
        properties = blob.get_blob_properties()
        if properties.size < 1:
            raise ValueError("The processed dataset is empty")
        if len(blob.download_blob(offset=0, length=1).readall()) != 1:
            raise ValueError("The processed dataset could not be read")
    return {"listing": "passed", "processed_dataset_read": "passed"}


if __name__ == "__main__":
    logging.disable(logging.CRITICAL)
    try:
        print(json.dumps(check_blob_access()))
    except Exception as error:
        print(f"Blob check failed ({type(error).__name__}); details suppressed", file=sys.stderr)
        sys.exit(1)
