"""Local database preparation checks without Docker or Azure dependencies."""

from pathlib import Path
import os
import subprocess
import sys
from unittest.mock import Mock

from cryptography import x509
from cryptography.hazmat.primitives import serialization
import pytest
from sqlalchemy.engine import make_url
import yaml

from scripts import airflow_local_database


def test_sync_probe_uses_native_postgresql_uri(monkeypatch):
    driver = Mock()
    monkeypatch.setitem(sys.modules, "psycopg2", driver)
    url = make_url("postgresql+psycopg2://airflow:local-test-only@airflow-postgres/airflow?sslmode=verify-full")
    airflow_local_database.sync_connection(url)
    driver.connect.assert_called_once_with(
        "postgresql://airflow:local-test-only@airflow-postgres/airflow?sslmode=verify-full",
        connect_timeout=5,
    )


def test_preparation_protects_secrets_and_matches_both_tls_drivers(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AIRFLOW_DATABASE_HOST", "unused.invalid")
    monkeypatch.setenv("AIRFLOW_DATABASE_PORT", "5432")
    airflow_local_database.prepare()
    directory = tmp_path / ".airflow-postgres"
    configuration = tmp_path / ".env.airflow.local"
    values = dict(line.split("=", 1) for line in configuration.read_text().splitlines())
    url = make_url(values["AIRFLOW__DATABASE__SQL_ALCHEMY_CONN"])
    assert (url.host, url.database, url.username) == ("airflow-postgres", "airflow", "airflow")
    assert url.query == {"sslmode": "verify-full", "sslrootcert": "/etc/airflow-db-ca/ca.crt"}
    assert make_url(values["AIRFLOW__DATABASE__SQL_ALCHEMY_CONN_ASYNC"]) == url.set(
        drivername="postgresql+asyncpg", query={"ssl": "verify-full"},
    )
    assert values["PGSSLROOTCERT"] == url.query["sslrootcert"]
    assert values["AIRFLOW__CORE__PARALLELISM"] == "1"
    assert values["AIRFLOW__DATABASE__SQL_ALCHEMY_MAX_OVERFLOW"] == "0"
    assert directory.stat().st_mode & 0o777 == 0o700
    for path in (configuration, directory / "ca.key", directory / "server.key", directory / "postgres.password"):
        assert path.stat().st_mode & 0o777 == 0o600
    assert len((directory / "postgres.password").read_text()) == 64
    assert (directory / "postgres.password").read_text() != url.password
    server = x509.load_pem_x509_certificate((directory / "server.crt").read_bytes())
    ca = x509.load_pem_x509_certificate((directory / "ca.crt").read_bytes())
    server.verify_directly_issued_by(ca)
    assert server.extensions.get_extension_for_class(x509.SubjectAlternativeName).value == (
        x509.SubjectAlternativeName([x509.DNSName("airflow-postgres")])
    )
    key = serialization.load_pem_private_key((directory / "server.key").read_bytes(), password=None)
    assert key.public_key().public_numbers() == server.public_key().public_numbers()
    rules = (directory / "pg_hba.conf").read_text().splitlines()
    assert rules.index("hostnossl all all all reject") < rules.index("hostssl airflow airflow all scram-sha-256")
    assert rules[-1] == "host all all all reject"
    output = capsys.readouterr().out
    assert url.password not in output
    assert (directory / "postgres.password").read_text() not in output
    before = configuration.read_bytes()
    with pytest.raises(FileExistsError):
        airflow_local_database.prepare()
    assert configuration.read_bytes() == before


@pytest.mark.parametrize("existing", [".env.airflow.local", ".airflow-postgres"])
def test_existing_configuration_blocks_preparation_before_changes(monkeypatch, tmp_path, existing):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / existing
    if existing.endswith("local"):
        path.write_text("preserve me")
    else:
        path.mkdir()
    with pytest.raises(FileExistsError):
        airflow_local_database.prepare()
    assert list(tmp_path.iterdir()) == [path]


def test_compose_keeps_database_separate_and_client_unprivileged():
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / "compose.airflow.local.yaml").read_text())
    assert config["name"] == "azure_mlops_airflow_local"
    assert set(config["services"]) == {
        "postgres", "database-client", "airflow-api", "airflow-scheduler", "airflow-dag-processor",
    }
    database = config["services"]["postgres"]
    client = config["services"]["database-client"]
    assert database["image"] == "postgres:16-bookworm"
    assert not database.get("ports")
    assert config["networks"]["metadata"]["internal"] is True
    assert config["volumes"]["postgres_data"]["name"] == "azure_mlops_airflow_local_postgres_data"
    assert database["mem_limit"] == "512m"
    assert "ssl=on" in database["command"]
    assert "password_encryption=scram-sha-256" in database["command"]
    assert database["environment"]["POSTGRES_PASSWORD_FILE"] == "/run/secrets/postgres_password"
    assert client["profiles"] == ["tools"]
    assert client["command"] == ["validate"]
    assert client["cap_drop"] == ["ALL"]
    assert client["read_only"] is True
    assert client["environment"]["HOME"] == "/home/airflow"
    assert client["environment"]["USER"] == "airflow"
    assert client["environment"]["LOGNAME"] == "airflow"
    assert client["tmpfs"] == ["/tmp:rw,nosuid,nodev,size=128m,mode=1777"]
    assert not client.get("secrets")
    assert all("server.key" not in mount and "postgres.password" not in mount and "docker.sock" not in mount
               for mount in client["volumes"])
    assert "mlflow-demo-access" not in config["networks"]


def test_local_runtime_is_paused_bounded_and_uses_existing_credentials():
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / "compose.airflow.local.yaml").read_text())
    services = config["services"]
    for name in ("airflow-api", "airflow-scheduler", "airflow-dag-processor"):
        service = services[name]
        assert service["profiles"] == ["runtime"]
        assert service["image"] == "azure-mlops-airflow:3.1.2-local-cli-20261029"
        assert service["environment"]["AIRFLOW__CORE__DAGS_ARE_PAUSED_AT_CREATION"] == "True"
        assert service["environment"]["AIRFLOW__CORE__EXECUTOR"] == "LocalExecutor"
        assert service["environment"]["AIRFLOW__CORE__EXECUTION_API_SERVER_URL"] == (
            "http://airflow-api:8080/execution/"
        )
        assert service["env_file"] == [".env.airflow.local"]
        assert service["read_only"] is True
        assert service["cap_drop"] == ["ALL"]
        assert not service.get("privileged")
        assert all("docker.sock" not in mount for mount in service["volumes"])
        assert "initialize" not in service["command"]
    assert services["airflow-api"]["ports"] == ["127.0.0.1:8080:8080"]
    assert not services["airflow-scheduler"].get("ports")
    assert not services["airflow-dag-processor"].get("ports")
    scheduler = services["airflow-scheduler"]
    assert scheduler["mem_limit"] == "1g"
    assert services["airflow-api"]["mem_limit"] == "768m"
    assert services["airflow-dag-processor"]["mem_limit"] == "512m"
    assert scheduler["networks"] == ["metadata", "runtime", "mlflow"]
    assert config["networks"]["mlflow"] == {"external": True, "name": "mlflow-demo-access"}
    assert scheduler["environment"]["MLFLOW_TRACKING_INSECURE_TLS"] == "false"
    for name, operation in (("airflow-scheduler", "scheduler-health"),
                            ("airflow-dag-processor", "dag-processor-health")):
        assert services[name]["healthcheck"]["test"] == [
            "CMD", "python", "-B", "-m", "scripts.airflow_runtime", operation,
        ]
    assert "MLFLOW_TRACKING_PASSWORD" not in scheduler["environment"]
    assert "${HOME}/.azure:/run/azure-login:ro" in scheduler["volumes"]
    for service in (services["airflow-api"], services["airflow-dag-processor"]):
        assert all(".azure:" not in mount and "mlflow-auth" not in mount for mount in service["volumes"])


def test_local_startup_wrapper_rejects_unexpected_commands():
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        ["/bin/sh", str(root / "scripts/start_airflow_local.sh"), "initialize"],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 1
    assert "Choose api-server, scheduler, or dag-processor" in result.stderr


@pytest.mark.parametrize("migration_status", [0, 1])
def test_local_service_starts_only_after_migration_check(tmp_path, migration_status):
    root = Path(__file__).resolve().parents[1]
    executable = tmp_path / "python"
    executable.write_text(
        '#!/bin/sh\nprintf "%s\\n" "$*" >> "$CALLS_FILE"\n'
        'case "$*" in *wait-for-migrations*) exit "$WAIT_STATUS";; esac\n',
    )
    executable.chmod(0o700)
    calls = tmp_path / "calls.txt"
    result = subprocess.run(
        ["/bin/sh", str(root / "scripts/start_airflow_local.sh"), "api-server"],
        env={**os.environ, "PATH": f"{tmp_path}:/bin", "CALLS_FILE": str(calls),
             "WAIT_STATUS": str(migration_status)}, capture_output=True, text=True,
    )
    recorded = calls.read_text().splitlines()
    assert recorded[0] == "-B -m scripts.airflow_runtime wait-for-migrations"
    if migration_status == 0:
        assert result.returncode == 0
        assert recorded[1:] == ["-B -m scripts.airflow_runtime api-server"]
    else:
        assert result.returncode == 1
        assert len(recorded) == 1
        assert "service was not started" in result.stderr


@pytest.mark.skipif(not os.environ.get("MLOPS_TEST_AIRFLOW_IMAGE"), reason="Opt-in local Docker image check")
def test_cli_starts_with_arbitrary_uid_and_explicit_runtime_identity():
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / "compose.airflow.local.yaml").read_text())
    environment = config["services"]["database-client"]["environment"]
    command = ["docker", "run", "--rm", "--pull", "never", "--network", "none",
               "--user", f"{os.getuid()}:0", "--memory", "768m", "--cpus", "1"]
    for key, value in environment.items():
        command.extend(["--env", f"{key}={value}"])
    command.extend(["--entrypoint", "python", os.environ["MLOPS_TEST_AIRFLOW_IMAGE"], "-B", "-c",
                    "import getpass, subprocess; assert getpass.getuser() == 'airflow'; "
                    "result = subprocess.run(['airflow', 'db', 'migrate', '--help'], capture_output=True); "
                    "assert result.returncode == 0; print('CLI identity check passed')"])
    result = subprocess.run(command, capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, "Airflow CLI startup regression; output suppressed"
    assert "CLI identity check passed" in result.stdout
