"""Prepare isolated Airflow metadata and start the existing LocalExecutor runtime."""

import argparse
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys


def database_url():
    """Refuse to migrate a database or role belonging to another application."""
    from sqlalchemy.engine import make_url

    url = make_url(os.environ["AIRFLOW__DATABASE__SQL_ALCHEMY_CONN"])
    if (url.drivername != "postgresql+psycopg2" or url.database != "airflow"
            or url.username != "airflow" or not url.host or not url.password):
        raise ValueError("Airflow requires its own PostgreSQL database and login, both named airflow")
    return url


def prepare_secret(destination):
    """Write credentials once to a protected local file, never to the console."""
    from cryptography.fernet import Fernet
    from sqlalchemy.engine import URL

    host = os.environ["AIRFLOW_DATABASE_HOST"]
    if not host or any(character.isspace() for character in host):
        raise ValueError("Set the approved private PostgreSQL hostname")
    url = URL.create(
        "postgresql+psycopg2", username="airflow", password=secrets.token_hex(32),
        host=host, port=int(os.environ.get("AIRFLOW_DATABASE_PORT", "5432")), database="airflow",
        query={"sslmode": "verify-full", "sslrootcert": "/etc/airflow-db-ca/ca.crt"},
    )
    values = {
        "AIRFLOW__DATABASE__SQL_ALCHEMY_CONN": url.render_as_string(hide_password=False),
        "AIRFLOW__DATABASE__SQL_ALCHEMY_CONN_ASYNC": url.set(
            drivername="postgresql+asyncpg", query={"ssl": "verify-full"},
        ).render_as_string(hide_password=False),
        "PGSSLROOTCERT": "/etc/airflow-db-ca/ca.crt",
        "AIRFLOW__CORE__FERNET_KEY": Fernet.generate_key().decode(),
        "AIRFLOW__API_AUTH__JWT_SECRET": secrets.token_hex(32),
        "AIRFLOW__API__SECRET_KEY": secrets.token_hex(32),
        "AIRFLOW_ADMIN_USERNAME": "airflow_admin",
        "AIRFLOW_ADMIN_PASSWORD": secrets.token_hex(32),
    }
    descriptor = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w") as stream:
        for name, value in values.items():
            stream.write(f"{name}={value}\n")
    print("Prepared protected Airflow configuration; existing files are never overwritten")


def prepare_database():
    """Create only a new airflow role/database; leave existing roles and databases alone."""
    import psycopg2

    url = database_url()
    # PGHOST/PGUSER/PGPASSWORD point to an approved administration connection.
    for name in ("PGHOST", "PGUSER", "PGPASSWORD"):
        if not os.environ.get(name):
            raise ValueError(f"Set {name} for the approved PostgreSQL administration connection")
    connection = psycopg2.connect(dbname="postgres", connect_timeout=10)
    connection.autocommit = True
    try:
        with connection.cursor() as cursor:
            cursor.execute("SELECT 1 FROM pg_roles WHERE rolname = 'airflow'")
            role_exists = cursor.fetchone() is not None
            cursor.execute("SELECT 1 FROM pg_database WHERE datname = 'airflow'")
            if role_exists or cursor.fetchone() is not None:
                raise ValueError("The airflow role or database already exists; inspect it without overwriting")
            cursor.execute(
                "CREATE ROLE airflow LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE "
                "NOINHERIT NOREPLICATION CONNECTION LIMIT 12 PASSWORD %s", (url.password,),
            )
            cursor.execute("CREATE DATABASE airflow OWNER airflow TEMPLATE template0 ENCODING 'UTF8'")
            cursor.execute("REVOKE ALL ON DATABASE airflow FROM PUBLIC")
    finally:
        connection.close()
    print("Created isolated airflow metadata database and restricted login")


def create_admin_and_pause_dag():
    """Preserve an existing admin password and pause any previously discovered DAG."""
    from airflow.providers.fab.auth_manager.cli_commands.user_command import get_application_builder
    from airflow.models.dag import DagModel
    from airflow.utils.session import create_session

    with get_application_builder() as builder:
        username = os.environ["AIRFLOW_ADMIN_USERNAME"]
        if builder.sm.find_user(username=username) is None:
            role = builder.sm.find_role("Admin")
            if role is None:
                raise RuntimeError("FAB Admin role was not initialized")
            user = builder.sm.add_user(
                username, "Airflow", "Admin", "airflow-admin@example.invalid", role,
                os.environ["AIRFLOW_ADMIN_PASSWORD"],
            )
            if not user:
                raise RuntimeError("Could not initialize the Airflow administrator")
    with create_session() as session:
        dag = session.query(DagModel).filter(DagModel.dag_id == "sku_forecasting_pipeline").one_or_none()
        if dag is not None:
            dag.is_paused = True


def initialize():
    """Migrate only Airflow and bootstrap FAB without credentials in subprocess arguments."""
    database_url()
    # First-time schema creation needs a third connection while two sessions are held.
    initialization_environment = os.environ.copy()
    initialization_environment["AIRFLOW__DATABASE__SQL_ALCHEMY_MAX_OVERFLOW"] = "1"
    print("Airflow initialization stage: database migration", flush=True)
    subprocess.run(
        ["airflow", "db", "migrate"], check=True, capture_output=True, text=True,
        env=initialization_environment,
    )
    print("Airflow initialization stage: FAB administrator", flush=True)
    subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "create-admin"],
        check=True, capture_output=True, text=True, env=initialization_environment,
    )
    print("Airflow metadata and authentication initialized; pipeline remains paused")


def check_service_health(component):
    """Read Airflow's heartbeat status without importing its CLI in every probe."""
    connection = HTTPConnection("airflow-api", 8080, timeout=3)
    try:
        connection.request("GET", "/api/v2/monitor/health")
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError("Airflow health endpoint is unavailable")
        report = json.loads(response.read(65536))
        if (report.get("metadatabase", {}).get("status") != "healthy"
                or report.get(component, {}).get("status") != "healthy"):
            raise RuntimeError("Airflow component heartbeat is not healthy")
    finally:
        connection.close()


def main():
    commands = {
        "api-server": ["api-server", "--host", "0.0.0.0", "--port", "8080", "--workers", "1"],
        "scheduler": ["scheduler"],
        "dag-processor": ["dag-processor"],
        "wait-for-migrations": ["db", "check-migrations", "--migration-wait-timeout", "300"],
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=[*commands, "prepare-secret", "prepare-database", "initialize", "create-admin", "scheduler-health", "dag-processor-health"])
    parser.add_argument("--secret-file", type=Path, default=Path(".env.airflow.local"))
    args = parser.parse_args()
    if args.operation in ("scheduler-health", "dag-processor-health"):
        check_service_health("scheduler" if args.operation == "scheduler-health" else "dag_processor")
        return
    if args.operation == "prepare-secret":
        prepare_secret(args.secret_file)
        return
    database_url()
    if args.operation == "prepare-database":
        prepare_database()
    elif args.operation == "initialize":
        initialize()
    elif args.operation == "create-admin":
        create_admin_and_pause_dag()
    else:
        os.execvp("airflow", ["airflow", *commands[args.operation]])


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        # Database driver and CLI errors can include a connection string or password.
        print(f"Airflow operation failed ({type(error).__name__}); output suppressed to protect credentials", file=sys.stderr)
        sys.exit(1)
