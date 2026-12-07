"""Prepare and verify only the isolated local Airflow PostgreSQL database."""

import argparse
import asyncio
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import secrets
import socket
import sys

from scripts import airflow_runtime


def write_private(path, content):
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as stream:
        stream.write(content)


def create_certificates(directory):
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

    now = datetime.now(timezone.utc)
    ca_key = rsa.generate_private_key(public_exponent=65537, key_size=3072)
    server_key = rsa.generate_private_key(public_exponent=65537, key_size=3072)
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Local Airflow database CA")])
    ca = (x509.CertificateBuilder().subject_name(ca_name).issuer_name(ca_name)
          .public_key(ca_key.public_key()).serial_number(x509.random_serial_number())
          .not_valid_before(now - timedelta(minutes=5)).not_valid_after(now + timedelta(days=365))
          .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
          .sign(ca_key, hashes.SHA256()))
    server = (x509.CertificateBuilder()
              .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "airflow-postgres")]))
              .issuer_name(ca_name).public_key(server_key.public_key())
              .serial_number(x509.random_serial_number())
              .not_valid_before(now - timedelta(minutes=5)).not_valid_after(now + timedelta(days=90))
              .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
              .add_extension(x509.SubjectAlternativeName([x509.DNSName("airflow-postgres")]), critical=False)
              .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
              .sign(ca_key, hashes.SHA256()))
    for name, key in (("ca.key", ca_key), ("server.key", server_key)):
        write_private(directory / name, key.private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption(),
        ))
    for name, certificate in (("ca.crt", ca), ("server.crt", server)):
        path = directory / name
        write_private(path, certificate.public_bytes(serialization.Encoding.PEM))
        path.chmod(0o644)


def prepare():
    directory = Path(".airflow-postgres")
    destination = Path(".env.airflow.local")
    if directory.exists() or destination.exists():
        raise FileExistsError("Inspect existing local database configuration; it is never overwritten")
    directory.mkdir(mode=0o700)
    create_certificates(directory)
    write_private(directory / "postgres.password", secrets.token_hex(32).encode())
    # Explicit rejects ensure that enabling server TLS cannot permit plaintext access.
    (directory / "pg_hba.conf").write_text(
        "local all postgres peer\n"
        "local all all reject\n"
        "hostnossl all all all reject\n"
        "hostssl airflow airflow all scram-sha-256\n"
        "hostssl postgres postgres all scram-sha-256\n"
        "host all all all reject\n", encoding="utf-8",
    )
    os.environ["AIRFLOW_DATABASE_HOST"] = "airflow-postgres"
    os.environ["AIRFLOW_DATABASE_PORT"] = "5432"
    airflow_runtime.prepare_secret(destination)
    with destination.open("a", encoding="utf-8") as stream:
        for name, value in {
            "AIRFLOW__CORE__PARALLELISM": "1",
            "AIRFLOW__CORE__MAX_ACTIVE_TASKS_PER_DAG": "1",
            "AIRFLOW__CORE__MAX_ACTIVE_RUNS_PER_DAG": "1",
            "AIRFLOW__DAG_PROCESSOR__PARSING_PROCESSES": "1",
            "AIRFLOW__DATABASE__SQL_ALCHEMY_POOL_SIZE": "2",
            "AIRFLOW__DATABASE__SQL_ALCHEMY_MAX_OVERFLOW": "0",
        }.items():
            stream.write(f"{name}={value}\n")
    print("Prepared private local database credentials and TLS certificates; nothing started")


def bootstrap():
    import psycopg2

    url = airflow_runtime.database_url()
    if url.host != "airflow-postgres":
        raise ValueError("Local bootstrap requires the dedicated Docker database hostname")
    os.environ.update(
        PGHOST=url.host, PGUSER="postgres", PGSSLMODE="verify-full",
        PGPASSWORD=Path("/run/secrets/postgres_password").read_text().strip(),
    )
    airflow_runtime.prepare_database()
    with psycopg2.connect(dbname="postgres", connect_timeout=5) as connection:
        with connection.cursor() as cursor:
            cursor.execute("REVOKE CONNECT ON DATABASE postgres FROM PUBLIC")
            cursor.execute("REVOKE CONNECT ON DATABASE template1 FROM PUBLIC")
    print("Local database isolation prepared; Airflow metadata is not initialized")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sync_connection(url):
    import psycopg2

    return psycopg2.connect(
        url.set(drivername="postgresql").render_as_string(hide_password=False), connect_timeout=5,
    )


def expect_sync_rejection(url):
    import psycopg2

    try:
        connection = sync_connection(url)
    except psycopg2.OperationalError:
        return
    connection.close()
    raise ValueError("An invalid database connection unexpectedly succeeded")


async def check_async(url, reject=False):
    import asyncpg
    from sqlalchemy import text
    from sqlalchemy.exc import DBAPIError
    from sqlalchemy.ext.asyncio import create_async_engine

    engine = create_async_engine(url, connect_args={"timeout": 5}, pool_size=1, max_overflow=0)
    try:
        try:
            async with engine.connect() as connection:
                identity = (await connection.execute(text("SELECT current_user, current_database()"))).one()
                require(tuple(identity) == ("airflow", "airflow"), "Unexpected async database identity")
                require(await connection.scalar(text(
                    "SELECT ssl FROM pg_stat_ssl WHERE pid = pg_backend_pid()"
                )), "Async connection is not encrypted")
        except (OSError, asyncpg.PostgresError, DBAPIError):
            if reject:
                return
            raise
        if reject:
            raise ValueError("An invalid async database connection unexpectedly succeeded")
    finally:
        await engine.dispose()


def validate(marker):
    from sqlalchemy.engine import make_url

    url = airflow_runtime.database_url()
    require(url.host == "airflow-postgres", "This check is only for the isolated local database")
    require(url.query.get("sslmode") == "verify-full", "Full TLS verification is required")
    async_url = make_url(os.environ["AIRFLOW__DATABASE__SQL_ALCHEMY_CONN_ASYNC"])
    require(async_url == url.set(drivername="postgresql+asyncpg", query={"ssl": "verify-full"}),
            "Async configuration must match the verified synchronous connection")
    with sync_connection(url) as connection:
        with connection.cursor() as cursor:
            cursor.execute("SELECT current_user, current_database()")
            require(cursor.fetchone() == ("airflow", "airflow"), "Unexpected database identity")
            cursor.execute("SELECT ssl, version FROM pg_stat_ssl WHERE pid = pg_backend_pid()")
            encrypted, protocol = cursor.fetchone()
            require(encrypted and protocol in ("TLSv1.2", "TLSv1.3"), "TLS 1.2 or later is required")
            cursor.execute("SELECT rolsuper, rolcreatedb, rolcreaterole, rolreplication, rolbypassrls, "
                           "rolconnlimit FROM pg_roles WHERE rolname = current_user")
            require(cursor.fetchone() == (False, False, False, False, False, 12), "Login is not restricted")
            cursor.execute("SELECT has_database_privilege(current_user, 'postgres', 'CONNECT'), "
                           "has_database_privilege(current_user, 'template1', 'CONNECT')")
            require(cursor.fetchone() == (False, False), "Login can access another database")
            cursor.execute("SELECT datname FROM pg_database WHERE NOT datistemplate")
            require({row[0] for row in cursor.fetchall()} == {"postgres", "airflow"},
                    "Unexpected databases in the dedicated PostgreSQL cluster")
            if marker == "write":
                cursor.execute("CREATE TABLE airflow_local_persistence_check (value text PRIMARY KEY)")
                cursor.execute("INSERT INTO airflow_local_persistence_check VALUES ('persistent_airflow_database')")
            elif marker == "verify":
                cursor.execute("SELECT value FROM airflow_local_persistence_check")
                require(cursor.fetchall() == [("persistent_airflow_database",)], "Persistence marker is missing")
                cursor.execute("DROP TABLE airflow_local_persistence_check")
    expect_sync_rejection(url.set(password=secrets.token_hex(32)))
    expect_sync_rejection(url.set(database="postgres"))
    expect_sync_rejection(url.set(query={"sslmode": "disable"}))
    address = socket.gethostbyname(url.host)
    expect_sync_rejection(url.set(host=address))
    asyncio.run(check_async(async_url))
    asyncio.run(check_async(async_url.set(host=address), reject=True))
    # A public system CA bundle cannot trust this private database CA.
    expect_sync_rejection(url.set(query={
        "sslmode": "verify-full", "sslrootcert": "/etc/ssl/certs/ca-certificates.crt",
    }))
    previous_ca = os.environ["PGSSLROOTCERT"]
    try:
        os.environ["PGSSLROOTCERT"] = "/etc/ssl/certs/ca-certificates.crt"
        asyncio.run(check_async(async_url, reject=True))
    finally:
        os.environ["PGSSLROOTCERT"] = previous_ca
    print(json.dumps({"sync_tls": "passed", "async_tls": "passed", "protocol": protocol,
                      "password_plaintext_hostname_ca_rejections": "passed",
                      "restricted_login_and_database_isolation": "passed", "persistence_marker": marker}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["prepare", "bootstrap", "validate"])
    parser.add_argument("--marker", choices=["none", "write", "verify"], default="none")
    args = parser.parse_args()
    if args.operation == "prepare":
        prepare()
    elif args.operation == "bootstrap":
        bootstrap()
    else:
        validate(args.marker)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"Local database operation failed ({type(error).__name__}); details suppressed", file=sys.stderr)
        sys.exit(1)
