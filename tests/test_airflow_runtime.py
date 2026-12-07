"""Check runtime preparation without connecting to PostgreSQL or Azure."""

import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import MagicMock, Mock

from cryptography.fernet import Fernet
import pytest
from sqlalchemy.engine import make_url

from scripts import airflow_runtime


@pytest.mark.parametrize("component,status,database_status,http_status,passes", [
    ("scheduler", "healthy", "healthy", 200, True),
    ("dag_processor", "healthy", "healthy", 200, True),
    ("scheduler", "unhealthy", "healthy", 200, False),
    ("dag_processor", None, "healthy", 200, False),
    ("scheduler", "healthy", "unhealthy", 200, False),
    ("scheduler", "healthy", "healthy", 503, False),
])
def test_lightweight_health_requires_real_component_and_database_health(
    monkeypatch, component, status, database_status, http_status, passes,
):
    import json
    connection = Mock()
    response = connection.getresponse.return_value
    response.status = http_status
    response.read.return_value = json.dumps({
        component: {"status": status}, "metadatabase": {"status": database_status},
    }).encode()
    factory = Mock(return_value=connection)
    monkeypatch.setattr(airflow_runtime, "HTTPConnection", factory)
    if passes:
        airflow_runtime.check_service_health(component)
    else:
        with pytest.raises(RuntimeError):
            airflow_runtime.check_service_health(component)
    factory.assert_called_once_with("airflow-api", 8080, timeout=3)
    connection.close.assert_called_once()


def test_health_probe_does_not_import_database_or_start_subprocesses(monkeypatch):
    probe = Mock()
    monkeypatch.setattr(airflow_runtime, "check_service_health", probe)
    monkeypatch.setattr(airflow_runtime, "database_url", Mock(side_effect=AssertionError))
    monkeypatch.setattr(airflow_runtime.subprocess, "run", Mock(side_effect=AssertionError))
    monkeypatch.setattr(sys, "argv", ["airflow_runtime.py", "scheduler-health"])
    airflow_runtime.main()
    probe.assert_called_once_with("scheduler")


@pytest.fixture
def database_environment(monkeypatch):
    monkeypatch.setenv(
        "AIRFLOW__DATABASE__SQL_ALCHEMY_CONN",
        "postgresql+psycopg2://airflow:local-test-only@database.invalid:5432/airflow",
    )
    for name, value in {
        "PGHOST": "database.invalid", "PGUSER": "local_admin", "PGPASSWORD": "local-test-only",
    }.items():
        monkeypatch.setenv(name, value)


@pytest.mark.parametrize("connection", [
    "sqlite:////tmp/airflow.db",
    "postgresql+psycopg2://airflow:local-test-only@database.invalid/mlflow",
    "postgresql+psycopg2://mlflow:local-test-only@database.invalid/airflow",
    "postgresql+psycopg2://airflow@database.invalid/airflow",
    "postgresql+psycopg2://airflow:local-test-only@/airflow",
])
def test_other_database_or_login_is_rejected(monkeypatch, connection):
    monkeypatch.setenv("AIRFLOW__DATABASE__SQL_ALCHEMY_CONN", connection)
    with pytest.raises(ValueError, match="own PostgreSQL database"):
        airflow_runtime.database_url()


def test_secret_is_private_valid_and_never_overwritten(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("AIRFLOW_DATABASE_HOST", "database.invalid")
    monkeypatch.setenv("AIRFLOW_DATABASE_PORT", "6432")
    destination = tmp_path / ".env.airflow.local"

    airflow_runtime.prepare_secret(destination)

    original = destination.read_bytes()
    values = dict(line.split("=", 1) for line in original.decode().splitlines())
    url = make_url(values["AIRFLOW__DATABASE__SQL_ALCHEMY_CONN"])
    assert (url.database, url.username, url.host, url.port) == (
        "airflow", "airflow", "database.invalid", 6432,
    )
    assert url.query == {"sslmode": "verify-full", "sslrootcert": "/etc/airflow-db-ca/ca.crt"}
    async_url = make_url(values["AIRFLOW__DATABASE__SQL_ALCHEMY_CONN_ASYNC"])
    assert async_url == url.set(drivername="postgresql+asyncpg", query={"ssl": "verify-full"})
    assert values["PGSSLROOTCERT"] == url.query["sslrootcert"]
    assert len(url.password) == 64
    Fernet(values["AIRFLOW__CORE__FERNET_KEY"])
    assert destination.stat().st_mode & 0o777 == 0o600
    with pytest.raises(FileExistsError):
        airflow_runtime.prepare_secret(destination)
    assert destination.read_bytes() == original
    output = capsys.readouterr().out
    for value in (url.password, values["AIRFLOW_ADMIN_PASSWORD"], values["AIRFLOW__API_AUTH__JWT_SECRET"]):
        assert value not in output


@pytest.mark.parametrize("host", ["", "database.invalid\nOTHER=value", "two hosts"])
def test_invalid_host_cannot_create_secret(monkeypatch, tmp_path, host):
    monkeypatch.setenv("AIRFLOW_DATABASE_HOST", host)
    destination = tmp_path / ".env.airflow.local"
    with pytest.raises(ValueError):
        airflow_runtime.prepare_secret(destination)
    assert not destination.exists()


@pytest.fixture
def postgres(monkeypatch, database_environment):
    driver = MagicMock()
    monkeypatch.setitem(sys.modules, "psycopg2", driver)
    connection = driver.connect.return_value
    cursor = connection.cursor.return_value.__enter__.return_value
    return driver, connection, cursor


@pytest.mark.parametrize("existing", [[(1,), None], [None, (1,)], [(1,), (1,)]])
def test_existing_role_or_database_is_never_modified(postgres, existing):
    _, connection, cursor = postgres
    cursor.fetchone.side_effect = existing
    with pytest.raises(ValueError, match="already exists"):
        airflow_runtime.prepare_database()
    statements = [call.args[0] for call in cursor.execute.call_args_list]
    assert len(statements) == 2
    assert all(statement.startswith("SELECT ") for statement in statements)
    connection.close.assert_called_once()


def test_new_database_uses_restricted_role_and_parameterized_password(postgres):
    driver, connection, cursor = postgres
    cursor.fetchone.side_effect = [None, None]

    airflow_runtime.prepare_database()

    driver.connect.assert_called_once_with(dbname="postgres", connect_timeout=10)
    assert connection.autocommit is True
    calls = cursor.execute.call_args_list
    role_statement, password_parameters = calls[2].args
    assert "NOSUPERUSER NOCREATEDB NOCREATEROLE" in role_statement
    assert "NOINHERIT NOREPLICATION CONNECTION LIMIT 12" in role_statement
    assert "local-test-only" not in role_statement
    assert password_parameters == ("local-test-only",)
    assert calls[3].args == ("CREATE DATABASE airflow OWNER airflow TEMPLATE template0 ENCODING 'UTF8'",)
    assert calls[4].args == ("REVOKE ALL ON DATABASE airflow FROM PUBLIC",)
    connection.close.assert_called_once()


@pytest.mark.parametrize("missing", ["PGHOST", "PGUSER", "PGPASSWORD"])
def test_missing_administration_configuration_cannot_connect(postgres, monkeypatch, missing):
    driver, _, _ = postgres
    monkeypatch.delenv(missing)
    with pytest.raises(ValueError, match=missing):
        airflow_runtime.prepare_database()
    driver.connect.assert_not_called()


def test_initialize_captures_output_and_keeps_credentials_out_of_arguments(
    database_environment, monkeypatch,
):
    monkeypatch.setenv("AIRFLOW__DATABASE__SQL_ALCHEMY_MAX_OVERFLOW", "0")
    run = Mock()
    monkeypatch.setattr(airflow_runtime.subprocess, "run", run)

    airflow_runtime.initialize()

    assert [call.args[0] for call in run.call_args_list] == [
        ["airflow", "db", "migrate"],
        [sys.executable, str(Path(airflow_runtime.__file__).resolve()), "create-admin"],
    ]
    for call in run.call_args_list:
        assert call.kwargs["check"] is True
        assert call.kwargs["capture_output"] is True
        assert call.kwargs["text"] is True
        assert call.kwargs["env"]["AIRFLOW__DATABASE__SQL_ALCHEMY_MAX_OVERFLOW"] == "1"
        assert call.kwargs["env"]["AIRFLOW__DATABASE__SQL_ALCHEMY_CONN"] == os.environ[
            "AIRFLOW__DATABASE__SQL_ALCHEMY_CONN"
        ]
    assert os.environ["AIRFLOW__DATABASE__SQL_ALCHEMY_MAX_OVERFLOW"] == "0"


@pytest.mark.parametrize("failed_stage", ["migration", "administrator"])
def test_initialize_identifies_failed_stage_without_printing_subprocess_output(
    database_environment, monkeypatch, capsys, failed_stage,
):
    failure = subprocess.CalledProcessError(
        1, ["airflow"], output="private-test-password", stderr="private-test-connection",
    )
    run = Mock(side_effect=[failure] if failed_stage == "migration" else [None, failure])
    monkeypatch.setattr(airflow_runtime.subprocess, "run", run)
    with pytest.raises(subprocess.CalledProcessError):
        airflow_runtime.initialize()
    output = capsys.readouterr().out
    assert "database migration" in output
    assert ("FAB administrator" in output) == (failed_stage == "administrator")
    assert "private-test-password" not in output
    assert "private-test-connection" not in output
    assert run.call_count == (1 if failed_stage == "migration" else 2)


@pytest.mark.parametrize("operation,arguments", [
    ("api-server", ["api-server", "--host", "0.0.0.0", "--port", "8080", "--workers", "1"]),
    ("scheduler", ["scheduler"]),
    ("dag-processor", ["dag-processor"]),
    ("wait-for-migrations", ["db", "check-migrations", "--migration-wait-timeout", "300"]),
])
def test_runtime_process_replaces_wrapper_without_starting_tasks(
    database_environment, monkeypatch, operation, arguments,
):
    execute = Mock()
    monkeypatch.setattr(airflow_runtime.os, "execvp", execute)
    monkeypatch.setattr(sys, "argv", ["airflow_runtime.py", operation])
    airflow_runtime.main()
    execute.assert_called_once_with("airflow", ["airflow", *arguments])


def test_cli_failure_does_not_print_connection_or_password(tmp_path):
    environment = os.environ.copy()
    # A bad port exception contains its value; the CLI must suppress that detail.
    environment["AIRFLOW_DATABASE_HOST"] = "database.invalid"
    environment["AIRFLOW_DATABASE_PORT"] = "private-test-value"
    result = subprocess.run(
        [sys.executable, str(Path(airflow_runtime.__file__).resolve()),
         "prepare-secret", "--secret-file", str(tmp_path / ".env.airflow.local")],
        env=environment, capture_output=True, text=True,
    )
    assert result.returncode == 1
    assert "ValueError" in result.stderr
    assert "private-test-value" not in result.stdout + result.stderr
    assert "Traceback" not in result.stderr


@pytest.mark.skipif(not os.environ.get("MLOPS_TEST_AIRFLOW_IMAGE"), reason="Opt-in local Docker image check")
def test_packaged_postgresql_drivers_load():
    """Load real PostgreSQL engines; pip check alone misses optional drivers."""
    result = subprocess.run([
        "docker", "run", "--rm", "--pull", "never", "--network", "none",
        "--memory", "1g", "--cpus", "1",
        "--env", "AIRFLOW_HOME=/tmp/airflow-driver-check",
        "--env", "AIRFLOW__DATABASE__SQL_ALCHEMY_CONN="
        "postgresql+psycopg2://airflow:local-test-only@database.invalid/airflow",
        "--env", "AIRFLOW__DATABASE__SQL_ALCHEMY_CONN_ASYNC="
        "postgresql+asyncpg://airflow:local-test-only@database.invalid/airflow?ssl=verify-full",
        "--entrypoint", "python", os.environ["MLOPS_TEST_AIRFLOW_IMAGE"], "-B", "-c",
        "from airflow import settings; from airflow.configuration import conf; "
        "assert settings.engine.dialect.driver == 'psycopg2'; "
        "assert settings.async_engine.dialect.driver == 'asyncpg'; "
        "assert conf.get('core', 'executor') == 'LocalExecutor'; "
        "print('PostgreSQL drivers loaded without connecting')",
    ], capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "PostgreSQL drivers loaded without connecting" in result.stdout
