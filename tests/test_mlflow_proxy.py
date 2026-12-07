"""Proxy safety checks; optional Docker tests use only disposable local fixtures."""

import base64
import hashlib
from http.client import HTTPConnection, RemoteDisconnected
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import socket
import ssl
import subprocess
import threading
import time
import uuid
from unittest.mock import MagicMock, Mock

import pytest
import yaml

from scripts import check_mlflow_proxy as preflight


PROJECT_DIRECTORY = Path(__file__).resolve().parents[1]
PROXY_CONFIGURATION = PROJECT_DIRECTORY / "nginx.mlflow.conf"


@pytest.fixture
def client_environment(monkeypatch):
    for name in ("MLFLOW_TRACKING_URI", "MLFLOW_TRACKING_SERVER_CERT_PATH",
                 "MLFLOW_TRACKING_INSECURE_TLS", "MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(preflight.socket, "getaddrinfo", lambda *args, **kwargs: [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.20.0.4", 443)),
    ])


@pytest.mark.parametrize("uri", ["http://tracking.mlflow.internal", "https://10.20.0.4", "https://public.example"])
def test_client_probe_requires_intended_https_endpoint(client_environment, monkeypatch, uri):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    report = preflight.check_client()
    assert report["status"] == "pending" and report["stage"] == "configuration"
    assert report["checks"] == {}


def test_client_probe_rejects_insecure_tls(client_environment, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_INSECURE_TLS", "true")
    report = preflight.check_client()
    assert report["stage"] == "configuration" and report["checks"] == {}


def test_client_probe_rejects_public_dns_answer(client_environment, monkeypatch):
    monkeypatch.setattr(preflight.socket, "getaddrinfo", lambda *args, **kwargs: [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("203.0.113.10", 443)),
    ])
    connect = Mock()
    monkeypatch.setattr(preflight.socket, "create_connection", connect)
    report = preflight.check_client()
    assert report["stage"] == "dns" and report["status"] == "pending"
    connect.assert_not_called()


def test_client_probe_reports_refused_port_without_secret_output(client_environment, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_USERNAME", "synthetic_user")
    monkeypatch.setenv("MLFLOW_TRACKING_PASSWORD", "synthetic_secret")
    monkeypatch.setattr(preflight.socket, "create_connection", Mock(side_effect=ConnectionRefusedError("synthetic_secret")))
    https = Mock()
    monkeypatch.setattr(preflight, "HTTPSConnection", https)
    report = preflight.check_client()
    assert report["checks"] == {"dns": "passed"} and report["stage"] == "tcp_443"
    assert "synthetic_secret" not in json.dumps(report)
    https.assert_not_called()


def test_client_probe_sends_no_http_when_certificate_validation_fails(client_environment, monkeypatch):
    connection = Mock()
    connection.connect.side_effect = ssl.SSLCertVerificationError("synthetic_secret")
    monkeypatch.setattr(preflight.socket, "create_connection", MagicMock())
    monkeypatch.setattr(preflight, "HTTPSConnection", Mock(return_value=connection))
    report = preflight.check_client()
    assert report["stage"] == "tls" and report["status"] == "pending"
    assert "synthetic_secret" not in json.dumps(report)
    connection.request.assert_not_called()


@pytest.mark.parametrize("unauthenticated_status", [200, 401])
def test_client_probe_authenticates_only_after_tls_and_401(client_environment, monkeypatch, unauthenticated_status):
    monkeypatch.setenv("MLFLOW_TRACKING_USERNAME", "synthetic_user")
    monkeypatch.setenv("MLFLOW_TRACKING_PASSWORD", "synthetic_secret")
    monkeypatch.setattr(preflight.socket, "create_connection", MagicMock())
    anonymous, authenticated = Mock(), Mock()
    anonymous.getresponse.return_value.status = unauthenticated_status
    anonymous.getresponse.return_value.read.return_value = b"{}"
    authenticated.getresponse.return_value.status = 200
    authenticated.getresponse.return_value.read.return_value = b'{"experiment":{"experiment_id":"0"}}'
    https = Mock(side_effect=[anonymous, authenticated])
    monkeypatch.setattr(preflight, "HTTPSConnection", https)
    report = preflight.check_client()
    context = https.call_args_list[0].kwargs["context"]
    assert context.check_hostname and context.verify_mode == ssl.CERT_REQUIRED
    if unauthenticated_status == 200:
        assert report["stage"] == "unauthenticated_api" and report["status"] == "pending"
        authenticated.request.assert_not_called()
    else:
        assert report["status"] == "passed"
        assert authenticated.request.call_args.args[0] == "GET"
        headers = authenticated.request.call_args.kwargs["headers"]
        assert headers["Authorization"].startswith("Basic ")
        assert "synthetic_secret" not in json.dumps(report)


def test_proxy_compose_is_separate_and_has_no_database_access(tmp_path):
    configuration = yaml.safe_load((PROJECT_DIRECTORY / "compose.mlflow.proxy.yaml").read_text())
    assert configuration["name"] == "azure_mlops_mlflow_proxy"
    assert set(configuration["services"]) == {"proxy"}
    proxy = configuration["services"]["proxy"]
    assert re.fullmatch(r"nginx@sha256:[0-9a-f]{64}", proxy["image"])
    assert proxy["platform"] == "linux/amd64"
    assert proxy["network_mode"] == "host"
    assert "ports" not in proxy and "depends_on" not in proxy
    assert proxy["read_only"] is True
    assert proxy["cap_drop"] == ["ALL"]
    assert set(proxy["cap_add"]) == {"NET_BIND_SERVICE", "SETUID", "SETGID", "CHOWN"}
    assert all(mount["read_only"] and not mount["bind"]["create_host_path"]
               for mount in proxy["volumes"])
    assert "postgres" not in json.dumps(configuration)
    result = subprocess.run([
        "docker", "compose", "--env-file", "/dev/null",
        "-f", str(PROJECT_DIRECTORY / "compose.mlflow.proxy.yaml"), "config", "--format", "json",
    ], capture_output=True, env={"PATH": os.defpath}, check=False)
    assert result.returncode == 0, "Compose parser rejected proxy configuration"
    rendered = json.loads(result.stdout)
    assert rendered["services"]["proxy"]["image"] == proxy["image"]
    assert set(rendered["services"]) == {"proxy"}


def test_all_routes_inherit_authentication_and_keep_upstream_local():
    configuration = PROXY_CONFIGURATION.read_text()
    assert len(re.findall(r"^\s*location\s", configuration, re.MULTILINE)) == 1
    assert 'auth_basic "MLflow private demo";' in configuration
    assert "auth_basic off" not in configuration
    assert "satisfy any" not in configuration
    assert "listen 10.20.0.4:443 ssl default_server;" in configuration
    assert "listen 80" not in configuration
    assert "proxy_pass http://127.0.0.1:5000;" in configuration
    assert "ssl_protocols TLSv1.2 TLSv1.3;" in configuration
    assert 'proxy_set_header Authorization "";' in configuration
    assert "proxy_set_header X-Forwarded-For $remote_addr;" in configuration
    assert "proxy_request_buffering off;" in configuration
    assert "proxy_buffering off;" in configuration
    assert "client_max_body_size 256m;" in configuration
    assert "access_log off;" in configuration
    for name in (".gitignore", ".dockerignore"):
        assert ".mlflow-proxy/" in (PROJECT_DIRECTORY / name).read_text().splitlines()


@pytest.fixture(scope="module")
def certificates(tmp_path_factory):
    directory = tmp_path_factory.mktemp("proxy_tls")
    directory.chmod(0o755)
    commands = [
        ["req", "-x509", "-newkey", "rsa:2048", "-noenc", "-sha256", "-days", "2",
         "-subj", "/CN=Disposable proxy test CA", "-keyout", "ca.key", "-out", "ca.crt",
         "-addext", "basicConstraints=critical,CA:TRUE,pathlen:0",
         "-addext", "keyUsage=critical,keyCertSign,cRLSign"],
        ["req", "-new", "-newkey", "rsa:2048", "-noenc", "-subj", "/CN=tracking.mlflow.internal",
         "-keyout", "server.key", "-out", "server.csr"],
        ["x509", "-req", "-in", "server.csr", "-CA", "ca.crt", "-CAkey", "ca.key",
         "-CAcreateserial", "-days", "1", "-sha256", "-extfile", "server.ext", "-out", "server.crt"],
    ]
    (directory / "server.ext").write_text(
        "basicConstraints=critical,CA:FALSE\nkeyUsage=critical,digitalSignature,keyEncipherment\n"
        "extendedKeyUsage=serverAuth\nsubjectAltName=DNS:tracking.mlflow.internal\n"
    )
    for command in commands:
        subprocess.run(["openssl", *command], cwd=directory, capture_output=True, check=True)
    (directory / "server.key").chmod(0o644)
    # This file is synthetic. Production permissions are root:nginx 0640.
    password_hash = subprocess.run(
        ["openssl", "passwd", "-6", "-salt", "rounds=100000$validation_salt", "-stdin"],
        input="synthetic_validation_password\n", text=True, capture_output=True, check=True,
    ).stdout.strip()
    (directory / "users.htpasswd").write_text("validation_user:" + password_hash + "\n")
    (directory / "users.htpasswd").chmod(0o644)
    return directory


def test_certificate_has_dns_san_and_server_purpose(certificates):
    result = subprocess.run([
        "openssl", "verify", "-CAfile", str(certificates / "ca.crt"),
        "-purpose", "sslserver", "-verify_hostname", "tracking.mlflow.internal",
        str(certificates / "server.crt"),
    ], capture_output=True, check=False)
    assert result.returncode == 0
    wrong_name = subprocess.run([
        "openssl", "verify", "-CAfile", str(certificates / "ca.crt"),
        "-verify_hostname", "wrong.mlflow.internal", str(certificates / "server.crt"),
    ], capture_output=True, check=False)
    assert wrong_name.returncode != 0


@pytest.fixture(scope="module")
def live_proxy(certificates):
    image = os.environ.get("MLFLOW_PROXY_TEST_IMAGE")
    if not image:
        pytest.skip("Set MLFLOW_PROXY_TEST_IMAGE to a locally pulled nginx digest for local runtime checks")
    pinned_image = yaml.safe_load((PROJECT_DIRECTORY / "compose.mlflow.proxy.yaml").read_text())["services"]["proxy"]["image"]
    if image != pinned_image:
        pytest.fail("Runtime checks must use exactly the image pinned in proxy Compose")
    observed_requests = []
    artifacts = {}

    class UpstreamHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            observed_requests.append((self.command, self.path, dict(self.headers), b""))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(artifacts.get(self.path, b"synthetic artifact contents"))

        def do_PUT(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            observed_requests.append((self.command, self.path, dict(self.headers), body))
            artifacts[self.path] = body
            self.send_response(200)
            self.end_headers()
            self.wfile.write(hashlib.sha256(body).hexdigest().encode())

        def log_message(self, *arguments):
            pass

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), UpstreamHandler)
    thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    thread.start()
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    configuration = PROXY_CONFIGURATION.read_text().replace(
        "10.20.0.4:443", f"127.0.0.1:{port}"
    ).replace("127.0.0.1:5000", f"127.0.0.1:{upstream.server_port}")
    configuration_path = certificates / "nginx.conf"
    configuration_path.write_text(configuration)
    name = "mlflow-proxy-test-" + uuid.uuid4().hex
    command = [
        "docker", "--host", "unix:///var/run/docker.sock", "run", "--detach", "--pull=never",
        "--name", name, "--network", "host", "--read-only", "--cap-drop=ALL",
        "--platform", "linux/amd64",
        "--cap-add=NET_BIND_SERVICE", "--cap-add=SETUID", "--cap-add=SETGID", "--cap-add=CHOWN",
        "--security-opt=no-new-privileges:true", "--memory=128m", "--cpus=0.25", "--pids-limit=64",
        "--tmpfs", "/tmp:size=16m,mode=1777,noexec,nosuid,nodev",
        "--mount", f"type=bind,src={certificates},dst=/etc/mlflow/proxy,readonly",
        "--mount", f"type=bind,src={configuration_path},dst=/etc/nginx/nginx.conf,readonly",
        "--entrypoint", "nginx", image, "-g", "daemon off;",
    ]
    try:
        subprocess.run(command, capture_output=True, check=True)
        for _ in range(100):
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                    break
            except OSError:
                time.sleep(0.1)
        else:
            logs = subprocess.run(["docker", "--host", "unix:///var/run/docker.sock", "logs", name],
                                  capture_output=True, text=True, check=False)
            pytest.fail("Disposable proxy did not start: " + logs.stderr)
        yield port, certificates, observed_requests
    finally:
        # Only our uniquely named disposable container is removed.
        subprocess.run(["docker", "--host", "unix:///var/run/docker.sock", "rm", "-f", name],
                       capture_output=True, check=False)
        upstream.shutdown()
        upstream.server_close()
        thread.join(timeout=3)


def request(live_proxy, method="GET", path="/", password=None, body=None, headers=None):
    port, certificates, _ = live_proxy
    context = ssl.create_default_context(cafile=str(certificates / "ca.crt"))
    connection = HTTPConnection("tracking.mlflow.internal", port, timeout=5)
    connection.sock = context.wrap_socket(
        socket.create_connection(("127.0.0.1", port), timeout=5),
        server_hostname="tracking.mlflow.internal",
    )
    request_headers = dict(headers or {})
    if password:
        token = base64.b64encode(("validation_user:" + password).encode()).decode()
        request_headers["Authorization"] = "Basic " + token
    try:
        connection.request(method, path, body=body, headers=request_headers)
        response = connection.getresponse()
        return response.status, dict(response.getheaders()), response.read()
    finally:
        connection.close()


@pytest.mark.parametrize("method,path", [
    ("GET", "/"), ("GET", "/health"), ("POST", "/api/2.0/mlflow/experiments/search"),
    ("GET", "/ajax-api/2.0/mlflow/experiments/search"),
    ("PUT", "/api/2.0/mlflow-artifacts/artifacts/test/model.bin"),
    ("GET", "/api/2.0/mlflow-artifacts/artifacts/test/model.bin"),
    ("GET", "/api/2.0/mlflow/registered-models/search"), ("OPTIONS", "/"),
])
def test_ui_api_and_artifacts_reject_missing_and_wrong_auth(live_proxy, method, path):
    before = len(live_proxy[2])
    for password in (None, "incorrect"):
        status, headers, _ = request(live_proxy, method, path, password=password)
        assert status == 401
        assert headers["WWW-Authenticate"].startswith("Basic ")
    assert len(live_proxy[2]) == before


def test_authenticated_artifact_integrity_and_forwarded_headers(live_proxy):
    body = b"disposable-model-bytes\x00\xff" * 4000
    path = "/api/2.0/mlflow-artifacts/artifacts/demo/model.bin"
    status, _, received = request(
        live_proxy, "PUT", path, "synthetic_validation_password", body,
        {"X-Forwarded-For": "untrusted", "X-Forwarded-Proto": "http", "Forwarded": "spoofed"},
    )
    assert status == 200
    assert received.decode() == hashlib.sha256(body).hexdigest()
    method, forwarded_path, headers, forwarded_body = live_proxy[2][-1]
    assert (method, forwarded_path, forwarded_body) == ("PUT", path, body)
    assert headers["Host"] == "tracking.mlflow.internal"
    assert headers["X-Forwarded-Proto"] == "https"
    assert headers["X-Forwarded-For"] == "127.0.0.1"
    assert "Authorization" not in headers and "Forwarded" not in headers
    status, _, downloaded = request(live_proxy, path=path, password="synthetic_validation_password")
    assert status == 200 and downloaded == body


@pytest.mark.parametrize("path", ["/", "/health", "/api/2.0/mlflow/registered-models/search"])
def test_authenticated_get_routes_reach_upstream(live_proxy, path):
    status, _, _ = request(live_proxy, path=path, password="synthetic_validation_password")
    assert status == 200
    assert live_proxy[2][-1][1] == path


def test_mlflow_sdk_uses_ca_and_credentials_for_artifact_upload(live_proxy, tmp_path, monkeypatch):
    from mlflow.store.artifact.http_artifact_repo import HttpArtifactRepository

    port, certificates, observed = live_proxy
    original_resolver = socket.getaddrinfo

    def local_resolver(host, *arguments, **keywords):
        if host == "tracking.mlflow.internal":
            host = "127.0.0.1"
        return original_resolver(host, *arguments, **keywords)

    monkeypatch.setattr(socket, "getaddrinfo", local_resolver)
    for name, value in {
        "MLFLOW_TRACKING_USERNAME": "validation_user",
        "MLFLOW_TRACKING_PASSWORD": "synthetic_validation_password",
        "MLFLOW_TRACKING_SERVER_CERT_PATH": str(certificates / "ca.crt"),
        "MLFLOW_ENABLE_PROXY_MULTIPART_UPLOAD": "false",
        "MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD": "false",
        "NO_PROXY": "tracking.mlflow.internal,127.0.0.1,localhost",
    }.items():
        monkeypatch.setenv(name, value)
    for name in ("MLFLOW_TRACKING_TOKEN", "MLFLOW_TRACKING_INSECURE_TLS", "MLFLOW_TRACKING_AUTH"):
        monkeypatch.delenv(name, raising=False)
    artifact = tmp_path / "sdk-model.bin"
    artifact.write_bytes(b"synthetic sdk artifact" * 2000)
    repository = HttpArtifactRepository(
        f"https://tracking.mlflow.internal:{port}/api/2.0/mlflow-artifacts/artifacts/sdk"
    )
    repository.log_artifact(str(artifact))
    assert observed[-1][3] == artifact.read_bytes()
    assert "Authorization" not in observed[-1][2]


def test_plain_http_on_tls_port_never_reaches_upstream(live_proxy):
    before = len(live_proxy[2])
    with socket.create_connection(("127.0.0.1", live_proxy[0]), timeout=5) as connection:
        connection.sendall(b"GET / HTTP/1.1\r\nHost: tracking.mlflow.internal\r\nConnection: close\r\n\r\n")
        assert b"400 Bad Request" in connection.recv(4096)
    assert len(live_proxy[2]) == before


def test_tls_rejects_untrusted_ca_and_wrong_hostname(live_proxy):
    port, certificates, _ = live_proxy
    for context, hostname in [
        (ssl.create_default_context(), "tracking.mlflow.internal"),
        (ssl.create_default_context(cafile=str(certificates / "ca.crt")), "wrong.mlflow.internal"),
    ]:
        with socket.create_connection(("127.0.0.1", port), timeout=5) as connection:
            with pytest.raises(ssl.SSLCertVerificationError):
                context.wrap_socket(connection, server_hostname=hostname)


def test_wrong_host_and_oversized_upload_never_reach_upstream(live_proxy):
    before = len(live_proxy[2])
    with pytest.raises(RemoteDisconnected):
        request(live_proxy, password="synthetic_validation_password", headers={"Host": "untrusted.internal"})
    status, _, _ = request(
        live_proxy, "PUT", "/api/2.0/mlflow-artifacts/artifacts/large.bin",
        "synthetic_validation_password", headers={"Content-Length": str(257 * 1024 * 1024)},
    )
    assert status == 413
    assert len(live_proxy[2]) == before


@pytest.mark.parametrize("problem", [None, "public_mlflow", "public_postgres", "public_database", "unhealthy"])
def test_vm_preflight_checks_actual_bindings_and_networks(problem):
    mlflow = {"status": "running", "health": "healthy",
              "ports": {"5000/tcp": [{"HostIp": "127.0.0.1", "HostPort": "5000"}]},
              "networks": {"database": {}, "egress": {}}}
    postgres = {"status": "running", "health": "healthy",
                "ports": {"5432/tcp": None}, "networks": {"database": {}}}
    internal = {"database": True, "egress": False}
    if problem == "public_mlflow":
        mlflow["ports"]["5000/tcp"][0]["HostIp"] = "0.0.0.0"
    elif problem == "public_postgres":
        postgres["ports"]["5432/tcp"] = [{"HostIp": "127.0.0.1", "HostPort": "5432"}]
    elif problem == "public_database":
        internal["database"] = False
    elif problem == "unhealthy":
        mlflow["health"] = "unhealthy"
    if problem:
        with pytest.raises(ValueError):
            preflight.validate_networking(mlflow, postgres, internal)
    else:
        preflight.validate_networking(mlflow, postgres, internal)


def test_vm_network_only_preflight_never_creates_or_starts_anything(monkeypatch):
    checks = []
    monkeypatch.setattr(preflight.os, "geteuid", lambda: 0)
    monkeypatch.setattr(preflight.sys, "argv", [preflight.__file__, "--network-only"])
    monkeypatch.setattr(preflight, "check_networking", lambda: checks.append("network"))
    monkeypatch.setattr(preflight, "check_protected_files", lambda path: pytest.fail("No TLS files needed yet"))
    preflight.main()
    assert checks == ["network"]


def test_encrypted_hash_delivery_round_trip_and_tamper_rejection(certificates, tmp_path):
    private_key, public_key = tmp_path / "transport.key", tmp_path / "transport.pub"
    source, encrypted, recovered = tmp_path / "users.htpasswd", tmp_path / "users.oaep", tmp_path / "recovered"
    password_hash = (certificates / "users.htpasswd").read_text().split(":", 1)[1]
    source.write_text("operator:" + password_hash + "training_job:" + password_hash)
    assert len(source.read_bytes()) <= 318  # RSA-3072 OAEP SHA-256 capacity.
    commands = [
        ["genpkey", "-algorithm", "RSA", "-pkeyopt", "rsa_keygen_bits:3072", "-out", str(private_key)],
        ["pkey", "-in", str(private_key), "-pubout", "-out", str(public_key)],
        ["pkeyutl", "-encrypt", "-pubin", "-inkey", str(public_key), "-in", str(source),
         "-out", str(encrypted), "-pkeyopt", "rsa_padding_mode:oaep",
         "-pkeyopt", "rsa_oaep_md:sha256", "-pkeyopt", "rsa_mgf1_md:sha256"],
    ]
    for command in commands:
        subprocess.run(["openssl", *command], capture_output=True, check=True)
    decrypt = ["openssl", "pkeyutl", "-decrypt", "-inkey", str(private_key), "-in", str(encrypted),
               "-out", str(recovered), "-pkeyopt", "rsa_padding_mode:oaep",
               "-pkeyopt", "rsa_oaep_md:sha256", "-pkeyopt", "rsa_mgf1_md:sha256"]
    subprocess.run(decrypt, capture_output=True, check=True)
    assert recovered.read_bytes() == source.read_bytes()
    ciphertext = bytearray(encrypted.read_bytes())
    ciphertext[100] ^= 1
    encrypted.write_bytes(ciphertext)
    assert subprocess.run(decrypt, capture_output=True, check=False).returncode != 0


def test_host_network_reaches_real_loopback_published_mlflow(live_proxy):
    """Use disposable MLflow 3.17.2 with the cloud stack's two-network topology."""
    image = os.environ["MLFLOW_PROXY_TEST_IMAGE"]
    prefix = "mlflow-proxy-network-test-" + uuid.uuid4().hex
    database, egress, container = prefix + "-database", prefix + "-egress", prefix + "-mlflow"

    def docker(*arguments, check=True):
        return subprocess.run(["docker", "--host", "unix:///var/run/docker.sock", *arguments],
                              capture_output=True, text=True, check=check, timeout=60)

    try:
        docker("network", "create", "--internal", database)
        docker("network", "create", egress)
        docker("run", "--detach", "--pull=never", "--name", container, "--network", egress,
               "--publish", "127.0.0.1::5000", "--tmpfs", "/mlflow:uid=10001,gid=10001,mode=0700",
               "--env", "MLFLOW_DISABLE_TELEMETRY=true", "--env", "MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false",
               "azure-mlops-mlflow-local:3.17.2", "mlflow", "server", "--host", "0.0.0.0",
               "--port", "5000", "--workers", "1", "--backend-store-uri", "sqlite:////mlflow/test.db",
               "--artifacts-destination", "/mlflow/artifacts", "--allowed-hosts", "127.0.0.1,localhost")
        docker("network", "connect", database, container)
        details = json.loads(docker("inspect", "--format",
                                   '{"ports":{{json .NetworkSettings.Ports}},"networks":{{json .NetworkSettings.Networks}}}',
                                   container).stdout)
        assert set(details["networks"]) == {database, egress}
        binding = details["ports"]["5000/tcp"][0]
        assert binding["HostIp"] == "127.0.0.1"
        endpoint = "http://127.0.0.1:" + binding["HostPort"] + "/health"
        from urllib.request import ProxyHandler, build_opener
        opener = build_opener(ProxyHandler({}))
        for _ in range(120):
            try:
                with opener.open(endpoint, timeout=1) as response:
                    if response.status == 200:
                        break
            except OSError:
                time.sleep(0.25)
        else:
            pytest.fail("Disposable MLflow did not become healthy")
        # Execute in the exact proxy image's host network namespace, not the test runner's.
        result = docker("run", "--rm", "--pull=never", "--network", "host", "--entrypoint",
                        "/bin/busybox", image, "wget", "-qO-", "-T", "5", endpoint)
        assert result.stdout.strip() == "OK"
        isolated = docker("run", "--rm", "--pull=never", "--network", egress, "--entrypoint",
                          "/bin/busybox", image, "wget", "-qO-", "-T", "2", endpoint, check=False)
        assert isolated.returncode != 0
    finally:
        docker("rm", "--force", container, check=False)
        docker("network", "rm", database, egress, check=False)
