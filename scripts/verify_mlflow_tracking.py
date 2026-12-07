"""Check backend storage on the VM, or an authenticated HTTPS client round trip."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import hashlib
import io
import json
import logging
import os
from pathlib import Path
import posixpath
import re
import tempfile
import time
from urllib.parse import urlsplit
from urllib.request import getproxies, proxy_bypass
from uuid import uuid4


PARAMETERS = {"sample_count": "3", "test_type": "tracking_smoke_test"}
METRICS = {"accuracy": 0.9, "loss": 0.1}
ARTIFACT = "validation/sample.json"
CONTENT = b'{"purpose":"MLflow tracking verification","values":[1,2,3]}\n'


def get_blob_location(destination, artifact_uri):
    """Map MLflow's proxied artifact path to the configured Blob destination."""
    from mlflow.store.artifact.azure_blob_artifact_repo import AzureBlobArtifactRepository

    container, account, prefix, suffix = AzureBlobArtifactRepository.parse_wasbs_uri(destination)
    uri = urlsplit(artifact_uri)
    if uri.scheme != "mlflow-artifacts" or uri.netloc or uri.query or uri.fragment:
        raise ValueError("Expected a server-proxied artifact location")
    if not re.fullmatch(r"/[0-9]+/[a-f0-9]{32}/artifacts", uri.path):
        raise ValueError("Unexpected run artifact path")
    path = posixpath.join(prefix, uri.path.lstrip("/"), ARTIFACT)
    return f"https://{account}.{suffix}", container, path


def check_postgres(experiment, run):
    """Read the existing database directly, using the container's credentials."""
    import psycopg2

    connection = psycopg2.connect(
        host="postgres", port=5432, dbname=os.environ["POSTGRES_DB"],
        user=os.environ["POSTGRES_USER"], password=os.environ["POSTGRES_PASSWORD"],
        connect_timeout=5, options="-c statement_timeout=10000",
    )
    try:
        connection.set_session(readonly=True, autocommit=True)
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT name, artifact_location, lifecycle_stage FROM experiments WHERE experiment_id = %s",
                (int(experiment.experiment_id),),
            )
            assert cursor.fetchone() == (experiment.name, experiment.artifact_location, "active")
            cursor.execute(
                "SELECT experiment_id, status, lifecycle_stage, artifact_uri FROM runs WHERE run_uuid = %s",
                (run.info.run_id,),
            )
            assert cursor.fetchone() == (
                int(experiment.experiment_id), "FINISHED", "active", run.info.artifact_uri,
            )
            cursor.execute("SELECT key, value FROM params WHERE run_uuid = %s", (run.info.run_id,))
            assert dict(cursor.fetchall()) == PARAMETERS
            cursor.execute("SELECT key, value, step FROM metrics WHERE run_uuid = %s", (run.info.run_id,))
            assert sorted(cursor.fetchall()) == sorted((key, value, 0) for key, value in METRICS.items())
    finally:
        connection.close()


def check_blob(destination, artifact_uri):
    """Read the exact uploaded blob using the VM identity and compare its bytes."""
    from azure.identity import ManagedIdentityCredential
    from azure.storage.blob import BlobServiceClient

    account_url, container, path = get_blob_location(destination, artifact_uri)
    with ManagedIdentityCredential() as credential:
        with BlobServiceClient(
            account_url=account_url, credential=credential,
            connection_timeout=5, read_timeout=15, retry_total=1,
        ) as storage:
            blob = storage.get_blob_client(container=container, blob=path)
            assert blob.get_blob_properties().size == len(CONTENT)
            assert blob.download_blob().readall() == CONTENT
    return {"account_url": account_url, "container": container, "path": path}


def verify(report, run_id=None, client_mode=False):
    """Create one isolated run, or recheck it without writing anything."""
    from mlflow import MlflowClient

    report["stage"] = "configuration"
    uri = os.environ["MLFLOW_TRACKING_URI"]
    destination = None
    if client_mode:
        if uri.rstrip("/") not in ("https://tracking.mlflow.internal", "https://tracking.mlflow.internal:443"):
            raise ValueError("Expected the private HTTPS tracking endpoint")
        if os.environ.get("MLFLOW_TRACKING_INSECURE_TLS", "false").lower() not in ("", "false", "0"):
            raise ValueError("TLS verification must remain enabled")
        if not Path(os.environ["MLFLOW_TRACKING_SERVER_CERT_PATH"]).is_file():
            raise ValueError("A trusted public CA bundle must be mounted")
        if not all(os.environ.get(key) for key in ("MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD")):
            raise ValueError("Inject the client account through Secret references")
        if any(os.environ.get(key) for key in ("MLFLOW_TRACKING_TOKEN", "MLFLOW_TRACKING_AUTH")):
            raise ValueError("This verification requires the prepared Basic authentication configuration")
        if getproxies() and not proxy_bypass("tracking.mlflow.internal"):
            raise ValueError("The private hostname must bypass configured HTTP proxies")
        report["scope"] = "https_client; direct PostgreSQL and Blob checks are not performed"
    else:
        if uri != "http://127.0.0.1:5000":
            raise ValueError("Run this check inside the existing MLflow container")
        if os.environ.get("AZURE_TOKEN_CREDENTIALS") != "ManagedIdentityCredential":
            raise ValueError("Expected the existing managed identity configuration")
        if any(os.environ.get(key) for key in ("AZURE_STORAGE_ACCESS_KEY", "AZURE_STORAGE_CONNECTION_STRING")):
            raise ValueError("Storage verification must use managed identity")
        destination = os.environ["MLFLOW_ARTIFACTS_DESTINATION"]
    client = MlflowClient(tracking_uri=uri)
    report["stage"] = "connectivity"
    assert client.get_experiment("0") is not None
    report["checks"]["connectivity"] = "passed"

    if run_id is None:
        report["stage"] = "logging"
        name = "tracking_validation_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid4().hex[:12]
        experiment_id = client.create_experiment(name, tags={"validation_only": "true"})
        report.update(experiment_name=name, experiment_id=experiment_id)
        run = client.create_run(experiment_id, tags={"validation_only": "true", "mlflow.runName": "tracking_check"})
        run_id = run.info.run_id
        report["run_id"] = run_id
        for key, value in PARAMETERS.items():
            client.log_param(run_id, key, value)
        for key, value in METRICS.items():
            client.log_metric(run_id, key, value, timestamp=int(time.time() * 1000), step=0)
        with tempfile.TemporaryDirectory(prefix="mlflow-tracking-check-") as directory:
            artifact = Path(directory) / "sample.json"
            artifact.write_bytes(CONTENT)
            client.log_artifact(run_id, str(artifact), artifact_path="validation")
        client.set_terminated(run_id, status="FINISHED")
        report["checks"]["logging"] = "passed"

    report["stage"] = "metadata_readback"
    client = MlflowClient(tracking_uri=uri)
    run = client.get_run(run_id)
    experiment = client.get_experiment(run.info.experiment_id)
    assert experiment.name.startswith("tracking_validation_")
    assert experiment.tags.get("validation_only") == "true"
    assert run.data.tags.get("validation_only") == "true"
    assert run.info.status == "FINISHED" and run.info.lifecycle_stage == "active"
    assert run.data.params == PARAMETERS and run.data.metrics == METRICS
    report.update(experiment_name=experiment.name, experiment_id=experiment.experiment_id, run_id=run_id)
    report["checks"]["metadata_readback"] = "passed"

    if not client_mode:
        report["stage"] = "postgres"
        check_postgres(experiment, run)
        report["checks"]["postgres"] = "passed"

    report["stage"] = "artifact_readback"
    files = client.list_artifacts(run_id, "validation")
    assert len(files) == 1 and files[0].path == ARTIFACT and not files[0].is_dir
    assert files[0].file_size == len(CONTENT)
    with tempfile.TemporaryDirectory(prefix="mlflow-tracking-download-") as directory:
        artifact = client.download_artifacts(run_id, ARTIFACT, directory)
        assert Path(artifact).read_bytes() == CONTENT
    report["artifact_sha256"] = hashlib.sha256(CONTENT).hexdigest()
    report["artifact_bytes"] = len(CONTENT)
    report["checks"]["artifact_readback"] = "passed"

    if not client_mode:
        report["stage"] = "azure_blob"
        report["blob"] = check_blob(destination, run.info.artifact_uri)
        report["checks"]["azure_blob_managed_identity"] = "passed"
    report["status"] = "passed"
    report["stage"] = "complete"
    report["test_data"] = "retained; local temporary files removed"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", help="Recheck this validation run without creating or modifying data")
    parser.add_argument("--client", action="store_true", help="Use trusted HTTPS/Basic auth without database or Blob credentials")
    args = parser.parse_args()
    if args.run_id and not re.fullmatch(r"[a-f0-9]{32}", args.run_id):
        parser.error("Expected a 32-character hexadecimal run ID")
    report = {"status": "failed", "checks": {}, "mode": "read_only" if args.run_id else "create_test"}
    logging.disable(logging.CRITICAL)
    try:
        # SDK diagnostics can contain credential-bearing URLs; return only our small report.
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            if args.client:
                verify(report, args.run_id, client_mode=True)
            else:
                verify(report, args.run_id)
    except Exception as error:
        report["error_type"] = type(error).__name__
    print(json.dumps(report, sort_keys=True))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
