"""Read-only VM proxy preflight and existing-pod HTTPS connectivity checks."""

import argparse
import base64
from http.client import HTTPSConnection
import importlib.util
import json
import os
from pathlib import Path
import re
import socket
import ssl
import stat
import subprocess
import sys
import urllib.request


DOCKER = ["docker", "--host", "unix:///var/run/docker.sock"]
DOCKER_ENVIRONMENT = {"PATH": os.defpath}
PROJECT_NAME = "azure_mlops_mlflow_cloud"


def check_client():
    """Read-only checks from an existing pod; never weaken TLS or print credentials."""
    report = {"status": "pending", "checks": {}, "stage": "configuration"}
    connection = None
    try:
        uri = os.environ.get("MLFLOW_TRACKING_URI", "https://tracking.mlflow.internal")
        if uri.rstrip("/") not in ("https://tracking.mlflow.internal", "https://tracking.mlflow.internal:443"):
            raise ValueError("Use the intended private HTTPS endpoint")
        if os.environ.get("MLFLOW_TRACKING_INSECURE_TLS", "false").lower() not in ("", "false", "0"):
            raise ValueError("TLS verification must remain enabled")
        host = "tracking.mlflow.internal"
        certificate = os.environ.get("MLFLOW_TRACKING_SERVER_CERT_PATH")
        username = os.environ.get("MLFLOW_TRACKING_USERNAME")
        password = os.environ.get("MLFLOW_TRACKING_PASSWORD")
        report["client_configuration"] = {
            "private_ca_configured": bool(certificate),
            "credentials_configured": bool(username and password),
            "mlflow_sdk_installed": importlib.util.find_spec("mlflow") is not None,
        }
        report["stage"] = "dns"
        addresses = sorted({item[4][0] for item in socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)})
        report["addresses"] = addresses
        if addresses != ["10.20.0.4"]:
            raise ValueError("The hostname must resolve only to the existing private VM IP")
        report["checks"]["dns"] = "passed"
        report["stage"] = "tcp_443"
        with socket.create_connection((host, 443), timeout=5):
            pass
        report["checks"]["tcp_443"] = "passed"
        report["stage"] = "tls"
        context = ssl.create_default_context(cafile=certificate)
        connection = HTTPSConnection(host, 443, context=context, timeout=5)
        connection.connect()
        report["checks"]["tls_chain_and_hostname"] = "passed"
        path = "/api/2.0/mlflow/experiments/get-by-name?experiment_name=Default"
        report["stage"] = "unauthenticated_api"
        connection.request("GET", path)
        response = connection.getresponse()
        if response.status != 401:
            raise ValueError("The proxy must require authentication on the API")
        response.read(16384)
        report["checks"]["unauthenticated_api_401"] = "passed"
        if not username or not password:
            report["stage"] = "credentials_required"
            return report
        report["stage"] = "authenticated_api"
        token = base64.b64encode((username + ":" + password).encode()).decode()
        connection.close()
        connection = HTTPSConnection(host, 443, context=context, timeout=5)
        connection.request("GET", path, headers={"Authorization": "Basic " + token})
        response = connection.getresponse()
        if response.status != 200 or "experiment" not in json.loads(response.read(16384)):
            raise ValueError("Authenticated experiment lookup did not succeed")
        report["checks"]["authenticated_api"] = "passed"
        report.update(status="passed", stage="complete")
    except Exception as error:
        # Network and authentication exceptions can contain URLs or request headers.
        report["error_type"] = type(error).__name__
    finally:
        if connection is not None:
            connection.close()
    return report


def command_output(command):
    """Never echo tool output on failure: it may contain operational details."""
    result = subprocess.run(command, env=DOCKER_ENVIRONMENT, capture_output=True,
                            text=True, timeout=30, check=False)
    if result.returncode:
        raise ValueError("A preflight command failed; inspect locally without sharing secrets.")
    return result.stdout.strip()


def inspect_service(service):
    identifiers = command_output([
        *DOCKER, "ps", "--quiet", "--filter", "label=com.docker.compose.project=" + PROJECT_NAME,
        "--filter", "label=com.docker.compose.service=" + service,
    ]).splitlines()
    if len(identifiers) != 1:
        raise ValueError("Expected exactly one running cloud " + service + " container.")
    # Select fields explicitly; never retrieve environment variables or health logs.
    template = ('{"status":{{json .State.Status}},"health":{{json .State.Health.Status}},'
                '"ports":{{json .NetworkSettings.Ports}},'
                '"networks":{{json .NetworkSettings.Networks}}}')
    return json.loads(command_output([*DOCKER, "inspect", "--format", template, identifiers[0]]))


def validate_networking(mlflow, postgres, internal_networks):
    for service in (mlflow, postgres):
        if service["status"] != "running" or service["health"] != "healthy":
            raise ValueError("MLflow and PostgreSQL must already be running and healthy.")
    bindings = mlflow["ports"].get("5000/tcp")
    published_ports = {port for port, bindings in mlflow["ports"].items() if bindings}
    if (bindings != [{"HostIp": "127.0.0.1", "HostPort": "5000"}]
            or published_ports != {"5000/tcp"}):
        raise ValueError("MLflow must publish exactly 127.0.0.1:5000 -> container 5000/tcp.")
    if any(bindings for bindings in postgres["ports"].values()):
        raise ValueError("PostgreSQL must have no published host ports.")
    database_networks = set(postgres["networks"])
    if (len(database_networks) != 1 or not database_networks <= set(mlflow["networks"])
            or not all(internal_networks[name] for name in database_networks)):
        raise ValueError("PostgreSQL must use one shared internal Docker database network.")
    if not any(not internal_networks[name] for name in mlflow["networks"]):
        raise ValueError("MLflow must retain its separate egress network.")


def check_networking():
    template = ('{"os":{{json .OSType}},"architecture":{{json .Architecture}},'
                '"security_options":{{json .SecurityOptions}}}')
    engine = json.loads(command_output([*DOCKER, "info", "--format", template]))
    if (engine["os"] != "linux" or engine["architecture"] not in ("amd64", "x86_64")
            or "rootless" in str(engine["security_options"])):
        raise ValueError("This proxy requires the reviewed rootful Linux amd64 Docker host topology.")
    mlflow = inspect_service("mlflow")
    postgres = inspect_service("postgres")
    names = set(mlflow["networks"]) | set(postgres["networks"])
    internal = {name: json.loads(command_output([
        *DOCKER, "network", "inspect", "--format", "{{json .Internal}}", name,
    ])) for name in names}
    validate_networking(mlflow, postgres, internal)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open("http://127.0.0.1:5000/health", timeout=5) as response:
        if response.status != 200:
            raise ValueError("The host loopback MLflow health request did not succeed.")
    print("PASS: healthy services, MLflow loopback publication, private database network, and host health.")
    print("The reviewed proxy uses Linux host networking, which shares this host loopback namespace.")


def check_protected_files(directory):
    for parent in (directory, *directory.parents):
        status = parent.lstat()
        if (stat.S_ISLNK(status.st_mode) or not stat.S_ISDIR(status.st_mode)
                or status.st_uid != 0 or stat.S_IMODE(status.st_mode) & 0o022):
            raise ValueError("Proxy directory ancestry must be root-owned, real, and not writable by others.")
    if directory.stat().st_gid != 101 or stat.S_IMODE(directory.stat().st_mode) != 0o750:
        raise ValueError("The proxy directory must be root:101 with mode 0750.")
    for name, mode, group in (
        ("server.key", 0o600, 0), ("users.htpasswd", 0o640, 101),
        ("server.crt", 0o644, 0), ("ca.crt", 0o644, 0),
    ):
        path = directory / name
        status = path.lstat()
        if (not stat.S_ISREG(status.st_mode) or status.st_uid != 0
                or status.st_gid != group or stat.S_IMODE(status.st_mode) != mode):
            raise ValueError(name + " has unsafe ownership, permissions, or file type.")
    if (directory / "ca.key").exists():
        raise ValueError("The CA private key must remain offline, outside the VM proxy directory.")
    entries = (directory / "users.htpasswd").read_text().splitlines()
    if len(entries) != 2 or {entry.split(":", 1)[0] for entry in entries} != {"operator", "training_job"}:
        raise ValueError("Expected separate operator and training_job accounts.")
    if not all(re.fullmatch(r"[a-z_]+:\$6\$rounds=100000\$[./A-Za-z0-9]{1,16}\$[./A-Za-z0-9]{86}",
                            entry) for entry in entries):
        raise ValueError("Expected the reviewed SHA-512-crypt password hash format; values were not printed.")
    command_output(["openssl", "verify", "-CAfile", str(directory / "ca.crt"),
                    "-purpose", "sslserver", "-verify_hostname", "tracking.mlflow.internal",
                    str(directory / "server.crt")])
    subject_alt_names = command_output([
        "openssl", "x509", "-in", str(directory / "server.crt"), "-noout", "-ext", "subjectAltName",
    ])
    if not re.search(r"\bDNS:tracking\.mlflow\.internal(?:,|\s|$)", subject_alt_names):
        raise ValueError("The server certificate must explicitly include the tracking DNS SAN.")
    for name in ("ca.crt", "server.crt"):
        command_output(["openssl", "x509", "-in", str(directory / name),
                        "-checkend", "864000", "-noout"])
    certificate_public_key = command_output([
        "openssl", "x509", "-in", str(directory / "server.crt"), "-pubkey", "-noout",
    ])
    key_public_key = command_output([
        "openssl", "pkey", "-in", str(directory / "server.key"), "-pubout",
    ])
    if certificate_public_key != key_public_key:
        raise ValueError("Server certificate and private key do not match.")
    print("PASS: protected files, separate password hashes, certificate chain/name/lifetime, and key match.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--network-only", action="store_true", help="Check before creating TLS/auth files")
    parser.add_argument("--client", action="store_true", help="Read-only DNS/TCP/TLS/auth test inside an existing AKS pod")
    arguments = parser.parse_args()
    if arguments.client:
        if arguments.network_only:
            parser.error("Choose either --client or --network-only")
        report = check_client()
        print(json.dumps(report, sort_keys=True))
        if report["status"] != "passed":
            raise SystemExit(1)
        return
    if os.geteuid() != 0:
        raise ValueError("Run this read-only preflight as root on the VM.")
    check_networking()
    if not arguments.network_only:
        check_protected_files(Path("/etc/mlflow/proxy"))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        print("Proxy preflight stopped: " + str(error), file=sys.stderr)
        sys.exit(1)
