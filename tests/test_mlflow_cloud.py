"""Local configuration and VM deployment guards; no containers or Azure calls."""

import asyncio
import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest
from sqlalchemy.engine import make_url
import yaml

from scripts import deploy_mlflow_vm as deployment
from scripts import verify_mlflow_tracking as tracking_check


PROJECT_DIRECTORY = Path(__file__).resolve().parents[1]


@pytest.fixture
def cloud_configuration():
    return yaml.safe_load((PROJECT_DIRECTORY / "compose.mlflow.cloud.yaml").read_text())


@pytest.fixture
def mounted_data(tmp_path, monkeypatch):
    mount_path = tmp_path / "postgres-data"
    data_path = mount_path / "postgresql"
    data_path.mkdir(parents=True)
    monkeypatch.setattr(deployment.os.path, "ismount", lambda path: path == mount_path)
    return mount_path, data_path


@pytest.fixture
def rendered_cloud_configuration(tmp_path, request):
    if not shutil.which("docker"):
        pytest.skip("Docker CLI and Compose are needed for the configuration parser")
    environment_file = tmp_path / "validation.env"
    environment_file.write_text(
        "POSTGRES_DB=validation\nPOSTGRES_USER=validation\n"
        "POSTGRES_PASSWORD=validation_only_not_a_secret\n"
    )
    if allowed_hosts := getattr(request, "param", None):
        with environment_file.open("a") as stream:
            stream.write("MLFLOW_SERVER_ALLOWED_HOSTS=" + allowed_hosts + "\n")
    command = [
        "docker", "compose", "--env-file", str(environment_file),
        "-f", str(PROJECT_DIRECTORY / "compose.mlflow.cloud.yaml"),
        "config", "--format", "json",
    ]
    # This parser does not contact the Docker daemon or inspect the VM bind path.
    result = deployment.subprocess.run(
        command, env={"PATH": os.defpath}, capture_output=True, text=True, check=True,
    )
    return json.loads(result.stdout)


def test_compose_renders_with_dummy_credentials_only(rendered_cloud_configuration, cloud_configuration):
    configuration = rendered_cloud_configuration
    services = configuration["services"]
    assert services["mlflow"]["environment"]["POSTGRES_DB"] == "validation"
    assert services["mlflow"]["environment"]["AZURE_TOKEN_CREDENTIALS"] == "ManagedIdentityCredential"
    assert "ports" not in services["postgres"]
    assert services["mlflow"]["ports"][0]["host_ip"] == "127.0.0.1"
    assert services["postgres"]["volumes"][0]["bind"]["create_host_path"] is False
    assert configuration["name"] == cloud_configuration["name"]


def test_private_networks_persistence_and_health(cloud_configuration):
    services = cloud_configuration["services"]
    postgres = services["postgres"]
    mlflow = services["mlflow"]
    assert postgres["image"] == "postgres:16-bookworm"
    assert postgres["volumes"][0]["source"] == "/mnt/postgres-data/postgresql"
    assert postgres["networks"] == ["database"]
    assert cloud_configuration["networks"]["database"]["internal"] is True
    assert mlflow["networks"]["egress"]["gw_priority"] == 1
    assert mlflow["depends_on"]["postgres"]["condition"] == "service_healthy"
    assert "psql -h 127.0.0.1" in postgres["healthcheck"]["test"][-1]
    for service in services.values():
        assert service["restart"] == "unless-stopped"
        assert service["healthcheck"]["timeout"] == "5s"
        assert service["logging"]["options"]["max-file"] == "3"
    assert mlflow["mem_limit"] == "1g"
    assert postgres["mem_limit"] == "384m"


def test_server_proxies_artifacts_and_escapes_database_password(cloud_configuration, monkeypatch):
    server = cloud_configuration["services"]["mlflow"]
    password = "dummy@:/?#%$'password"
    destination = "wasbs://models@mlopsstoragegaurav2026.blob.core.windows.net/mlflow"
    for key, value in {
        "POSTGRES_DB": "mlflow", "POSTGRES_USER": "mlflow",
        "POSTGRES_PASSWORD": password, "MLFLOW_ARTIFACTS_DESTINATION": destination,
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("MLFLOW_BACKEND_STORE_URI", "unused")
    captured = []
    monkeypatch.setattr(os, "execvp", lambda executable, arguments: captured.extend(arguments))
    exec(server["command"][-1], {})
    database_url = make_url(os.environ["MLFLOW_BACKEND_STORE_URI"])
    assert database_url.password == password
    assert database_url.host == "postgres"
    assert database_url.drivername == "postgresql+psycopg2"
    assert "--serve-artifacts" in captured
    assert "--default-artifact-root" not in captured
    assert captured[captured.index("--artifacts-destination") + 1] == destination
    assert captured[captured.index("--workers") + 1] == "1"
    # MLflow reads the Compose-provided environment; a CLI literal must not override it.
    assert "--allowed-hosts" not in captured
    assert "--disable-security-middleware" not in captured
    assert "AZURE_STORAGE_ACCESS_KEY" not in server["environment"]
    assert "AZURE_STORAGE_CONNECTION_STRING" not in server["environment"]


def test_allowed_hosts_use_explicit_ports_and_keep_security_enabled(rendered_cloud_configuration):
    from src.mlflow_tracking import DEFAULT_TRACKING_URI

    server = rendered_cloud_configuration["services"]["mlflow"]
    environment = server["environment"]
    allowed_hosts = environment["MLFLOW_SERVER_ALLOWED_HOSTS"].split(",")
    assert set(allowed_hosts) == {
        "tracking.mlflow.internal", "localhost", "localhost:5000",
        "127.0.0.1", "127.0.0.1:5000",
    }
    assert urlsplit(DEFAULT_TRACKING_URI).netloc in allowed_hosts
    assert not any("*" in host for host in allowed_hosts)
    assert environment.get("MLFLOW_SERVER_DISABLE_SECURITY_MIDDLEWARE", "false") == "false"


@pytest.mark.parametrize(
    "rendered_cloud_configuration", ["tracking.mlflow.internal,127.0.0.1:5000"], indirect=True,
)
def test_protected_environment_can_override_allowed_hosts(rendered_cloud_configuration, monkeypatch):
    from mlflow.server.fastapi_security import get_allowed_hosts

    environment = rendered_cloud_configuration["services"]["mlflow"]["environment"]
    monkeypatch.setenv("MLFLOW_SERVER_ALLOWED_HOSTS", environment["MLFLOW_SERVER_ALLOWED_HOSTS"])
    assert get_allowed_hosts() == ["tracking.mlflow.internal", "127.0.0.1:5000"]


@pytest.mark.parametrize("host,expected_status", [
    ("127.0.0.1:5000", 200),
    ("localhost:5000", 200),
    ("tracking.mlflow.internal", 200),
    ("attacker.example:5000", 403),
    ("127.0.0.1:5001", 403),
    ("tracking.mlflow.internal.attacker.example", 403),
    ("10.20.0.4:5000", 403),
])
def test_experiment_api_host_validation(rendered_cloud_configuration, monkeypatch, host, expected_status):
    from fastapi import FastAPI
    from mlflow.server.fastapi_security import init_fastapi_security
    from mlflow.server.security_utils import INVALID_HOST_MSG

    environment = rendered_cloud_configuration["services"]["mlflow"]["environment"]
    monkeypatch.setenv("MLFLOW_SERVER_ALLOWED_HOSTS", environment["MLFLOW_SERVER_ALLOWED_HOSTS"])
    monkeypatch.delenv("MLFLOW_SERVER_DISABLE_SECURITY_MIDDLEWARE", raising=False)
    app = FastAPI()

    # A synthetic read-only route exercises MLflow's real middleware without a database.
    @app.get("/api/2.0/mlflow/experiments/get-by-name")
    async def get_experiment(experiment_name: str):
        return {"experiment": {"name": experiment_name}}

    init_fastapi_security(app)
    messages = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        messages.append(message)

    # Call ASGI in memory, with no sockets, HTTP client dependency, or running services.
    asyncio.run(app({
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
        "method": "GET", "scheme": "http", "root_path": "",
        "path": "/api/2.0/mlflow/experiments/get-by-name",
        "query_string": b"experiment_name=validation", "headers": [(b"host", host.encode())],
        "server": ("127.0.0.1", 5000), "client": ("127.0.0.1", 12345),
    }, receive, send))
    assert messages[0]["status"] == expected_status
    body = b"".join(message.get("body", b"") for message in messages)
    if expected_status == 403:
        assert body.decode() == INVALID_HOST_MSG
    else:
        assert json.loads(body)["experiment"]["name"] == "validation"


def test_previous_allowlist_rejected_default_client_port():
    from mlflow.server.security_utils import is_allowed_host_header

    previous_hosts = ["tracking.mlflow.internal", "localhost", "127.0.0.1"]
    assert not is_allowed_host_header(previous_hosts, "127.0.0.1:5000")
    assert not is_allowed_host_header(previous_hosts, "localhost:5000")


def test_cloud_image_pins_server_and_azure_dependencies():
    dockerfile = (PROJECT_DIRECTORY / "Dockerfile.mlflow.cloud").read_text()
    for dependency in (
        "mlflow==3.17.2", "psycopg2-binary==2.9.13",
        "azure-storage-blob==12.31.0", "azure-identity==1.26.0",
    ):
        assert dependency in dockerfile
    assert "USER mlflow" in dockerfile


def test_empty_directory_is_accepted_without_modification(mounted_data):
    mount_path, data_path = mounted_data
    assert deployment.validate_data_directory(mount_path, data_path) is False
    assert list(data_path.iterdir()) == []


def test_missing_mount_is_rejected(mounted_data, monkeypatch):
    mount_path, data_path = mounted_data
    monkeypatch.setattr(deployment.os.path, "ismount", lambda path: False)
    with pytest.raises(ValueError, match="already be mounted"):
        deployment.validate_data_directory(mount_path, data_path)


@pytest.mark.parametrize("contents", ["unknown files", "lost+found"])
def test_non_database_contents_are_preserved_and_rejected(mounted_data, contents):
    mount_path, data_path = mounted_data
    marker = data_path / contents
    marker.write_text("preserve me")
    with pytest.raises(ValueError, match="nonempty without PG_VERSION"):
        deployment.validate_data_directory(mount_path, data_path)
    assert marker.read_text() == "preserve me"


@pytest.mark.parametrize("version", ["15", "17", "18"])
def test_other_postgres_versions_are_preserved_and_rejected(mounted_data, version):
    mount_path, data_path = mounted_data
    marker = data_path / "PG_VERSION"
    marker.write_text(version)
    with pytest.raises(ValueError, match="not version 16"):
        deployment.validate_data_directory(mount_path, data_path)
    assert marker.read_text() == version


def test_existing_postgres_16_is_accepted_without_modification(mounted_data):
    mount_path, data_path = mounted_data
    (data_path / "PG_VERSION").write_text("16\n")
    (data_path / "global").mkdir()
    control_file = data_path / "global" / "pg_control"
    control_file.write_bytes(b"existing database marker")
    assert deployment.validate_data_directory(mount_path, data_path) is True
    assert control_file.read_bytes() == b"existing database marker"


def test_incomplete_database_is_rejected(mounted_data):
    mount_path, data_path = mounted_data
    (data_path / "PG_VERSION").write_text("16")
    with pytest.raises(ValueError, match="incomplete"):
        deployment.validate_data_directory(mount_path, data_path)


def test_symlinked_data_directory_is_rejected(mounted_data, tmp_path):
    mount_path, data_path = mounted_data
    data_path.rmdir()
    data_path.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="real directory"):
        deployment.validate_data_directory(mount_path, data_path)


def test_credentials_are_created_once_and_preserved(tmp_path):
    environment_file = tmp_path / "config" / "mlflow.env"
    deployment.prepare_environment(environment_file, database_exists=False, deploy=True)
    original = environment_file.read_bytes()
    assert environment_file.stat().st_mode & 0o777 == 0o600
    assert len(original.split(b"POSTGRES_PASSWORD=")[1].strip()) == 64
    deployment.prepare_environment(environment_file, database_exists=True, deploy=True)
    assert environment_file.read_bytes() == original
    assert list(environment_file.parent.iterdir()) == [environment_file]


@pytest.mark.parametrize("database_exists,deploy", [(True, True), (False, False)])
def test_missing_credentials_fail_safely(tmp_path, database_exists, deploy):
    environment_file = tmp_path / "config" / "mlflow.env"
    with pytest.raises(ValueError):
        deployment.prepare_environment(environment_file, database_exists, deploy)
    assert not environment_file.parent.exists()


def test_readable_secret_file_is_rejected(tmp_path):
    environment_file = tmp_path / "mlflow.env"
    environment_file.write_text("POSTGRES_PASSWORD=dummy\n")
    environment_file.chmod(0o644)
    with pytest.raises(ValueError, match="0600"):
        deployment.prepare_environment(environment_file, database_exists=True, deploy=True)


def test_writable_secret_directory_is_rejected_without_creating_credentials(tmp_path):
    configuration_directory = tmp_path / "config"
    configuration_directory.mkdir(mode=0o777)
    configuration_directory.chmod(0o777)
    environment_file = configuration_directory / "mlflow.env"
    with pytest.raises(ValueError, match="not writable by others"):
        deployment.prepare_environment(environment_file, database_exists=False, deploy=True)
    assert not environment_file.exists()


def test_default_vm_check_never_pulls_builds_or_starts(mounted_data, tmp_path, monkeypatch):
    mount_path, data_path = mounted_data
    environment_file = tmp_path / "config" / "mlflow.env"
    deployment.prepare_environment(environment_file, database_exists=False, deploy=True)
    monkeypatch.setattr(deployment, "DATA_MOUNT", mount_path)
    monkeypatch.setattr(deployment, "DATA_DIRECTORY", data_path)
    monkeypatch.setattr(deployment, "ENVIRONMENT_FILE", environment_file)
    monkeypatch.setattr(deployment.os, "geteuid", lambda: 0)
    environment_checks = []
    monkeypatch.setattr(
        deployment, "prepare_environment",
        lambda *arguments: environment_checks.append(arguments),
    )
    monkeypatch.setattr(deployment.sys, "argv", [str(PROJECT_DIRECTORY / "scripts/deploy_mlflow_vm.py")])
    commands = []
    monkeypatch.setattr(deployment, "run_command", lambda command, **kwargs: commands.append(command))
    deployment.main()
    assert len(commands) == 3
    assert commands[-1][-2:] == ["config", "--quiet"]
    assert all(not any(action in command for action in ("pull", "build", "up", "run")) for command in commands)
    assert environment_checks == [(environment_file, False, False)]


def test_deployment_rechecks_mount_before_starting(mounted_data, tmp_path, monkeypatch):
    mount_path, data_path = mounted_data
    monkeypatch.setattr(deployment, "DATA_MOUNT", mount_path)
    monkeypatch.setattr(deployment, "DATA_DIRECTORY", data_path)
    monkeypatch.setattr(deployment, "ENVIRONMENT_FILE", tmp_path / "mlflow.env")
    monkeypatch.setattr(deployment.os, "geteuid", lambda: 0)
    monkeypatch.setattr(deployment, "prepare_environment", lambda *arguments: None)
    monkeypatch.setattr(deployment.sys, "argv", [deployment.__file__, "--deploy"])
    commands = []

    def fake_docker(command, **kwargs):
        commands.append(command)
        if command[-2:] == ["build", "mlflow"]:
            monkeypatch.setattr(deployment.os.path, "ismount", lambda path: False)

    monkeypatch.setattr(deployment, "run_command", fake_docker)
    with pytest.raises(ValueError, match="already be mounted"):
        deployment.main()
    assert commands[-1][-2:] == ["build", "mlflow"]
    assert all("up" not in command for command in commands)
    assert list(data_path.iterdir()) == []


def test_docker_failure_does_not_echo_credentials(monkeypatch):
    monkeypatch.setattr(
        deployment.subprocess, "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=1, stdout="dummy_secret", stderr="dummy_secret"),
    )
    with pytest.raises(RuntimeError) as error:
        deployment.run_command(deployment.compose_command("config", "--quiet"))
    assert "dummy_secret" not in str(error.value)
    assert "Output suppressed" in str(error.value)


def test_compose_uses_only_protected_file_configuration():
    command = deployment.compose_command("config", "--quiet")
    assert command[command.index("--env-file") + 1] == "/etc/mlflow/mlflow.env"
    assert command[command.index("-f") + 1].endswith("compose.mlflow.cloud.yaml")
    assert "POSTGRES_PASSWORD" not in deployment.DOCKER_ENVIRONMENT
    assert "AZURE_STORAGE_ACCESS_KEY" not in deployment.DOCKER_ENVIRONMENT


def test_tracking_check_maps_proxy_path_to_configured_blob():
    run_id = "a" * 32
    location = tracking_check.get_blob_location(
        "wasbs://models@validationstorage.blob.core.windows.net/mlflow",
        f"mlflow-artifacts:/12/{run_id}/artifacts",
    )
    assert location == (
        "https://validationstorage.blob.core.windows.net", "models",
        f"mlflow/12/{run_id}/artifacts/validation/sample.json",
    )


@pytest.mark.parametrize("artifact_uri", [
    "file:///tmp/artifacts", "mlflow-artifacts://other-server/12/run/artifacts",
    "mlflow-artifacts:/12/../artifacts", "mlflow-artifacts:/12/run/artifacts",
    "mlflow-artifacts:/12/" + "a" * 32 + "/artifacts?token=dummy",
])
def test_tracking_check_rejects_unexpected_artifact_locations(artifact_uri):
    with pytest.raises(ValueError):
        tracking_check.get_blob_location(
            "wasbs://models@validationstorage.blob.core.windows.net/mlflow", artifact_uri,
        )


def test_tracking_recheck_uses_read_only_client_operations(monkeypatch):
    from unittest.mock import Mock
    import mlflow

    run_id = "a" * 32
    experiment = SimpleNamespace(
        name="tracking_validation_unit_test", experiment_id="12", tags={"validation_only": "true"},
    )
    run = SimpleNamespace(
        info=SimpleNamespace(
            run_id=run_id, experiment_id="12", status="FINISHED", lifecycle_stage="active",
            artifact_uri=f"mlflow-artifacts:/12/{run_id}/artifacts",
        ),
        data=SimpleNamespace(
            params=tracking_check.PARAMETERS, metrics=tracking_check.METRICS,
            tags={"validation_only": "true"},
        ),
    )
    # A client with no write methods fails immediately if the recheck attempts a mutation.
    client = Mock(spec=["get_experiment", "get_run", "list_artifacts", "download_artifacts"])
    client.get_experiment.return_value = experiment
    client.get_run.return_value = run
    client.list_artifacts.return_value = [SimpleNamespace(
        path=tracking_check.ARTIFACT, is_dir=False, file_size=len(tracking_check.CONTENT),
    )]

    def download(run_id, path, directory):
        target = Path(directory) / "sample.json"
        target.write_bytes(tracking_check.CONTENT)
        return str(target)

    client.download_artifacts.side_effect = download
    monkeypatch.setattr(mlflow, "MlflowClient", lambda **kwargs: client)
    monkeypatch.setattr(tracking_check, "check_postgres", lambda *args: None)
    monkeypatch.setattr(tracking_check, "check_blob", lambda *args: {"path": "test"})
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    monkeypatch.setenv("AZURE_TOKEN_CREDENTIALS", "ManagedIdentityCredential")
    monkeypatch.setenv("MLFLOW_ARTIFACTS_DESTINATION", "wasbs://models@validationstorage.blob.core.windows.net/mlflow")
    for key in ("AZURE_STORAGE_ACCESS_KEY", "AZURE_STORAGE_CONNECTION_STRING"):
        monkeypatch.delenv(key, raising=False)
    report = {"checks": {}}
    tracking_check.verify(report, run_id)
    assert report["status"] == "passed"
    assert "logging" not in report["checks"]


def test_tracking_check_suppresses_secret_diagnostics(monkeypatch, capsys):
    def fail(report, run_id):
        print("dummy_secret")
        report["stage"] = "test_failure"
        raise RuntimeError("dummy_secret")

    monkeypatch.setattr(tracking_check, "verify", fail)
    monkeypatch.setattr(tracking_check.logging, "disable", lambda level: None)
    monkeypatch.setattr(deployment.sys, "argv", ["verify_mlflow_tracking.py"])
    assert tracking_check.main() == 1
    output = capsys.readouterr()
    assert "dummy_secret" not in output.out + output.err
    report = json.loads(output.out)
    assert report["error_type"] == "RuntimeError" and report["stage"] == "test_failure"
