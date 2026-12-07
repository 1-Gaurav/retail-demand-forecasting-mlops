"""Check the existing VM, or explicitly deploy/roll back only the private proxy."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import ssl
import subprocess
import sys
import time
import urllib.error
import urllib.request

if __package__:
    from . import check_mlflow_proxy as preflight
else:
    import check_mlflow_proxy as preflight


project_directory = Path(__file__).resolve().parents[1]


def run(command):
    result = subprocess.run(command, env=preflight.DOCKER_ENVIRONMENT,
                            capture_output=True, text=True, timeout=60, check=False)
    if result.returncode:
        raise ValueError("Command failed; captured diagnostics were suppressed to protect credentials")
    return result.stdout.strip()


def compose(*arguments):
    return [*preflight.DOCKER, "compose", "--project-directory", str(project_directory),
            "--project-name", "azure_mlops_mlflow_proxy", "--env-file", "/dev/null",
            "-f", str(project_directory / "compose.mlflow.proxy.yaml"), *arguments]


def check_host_validation():
    """Use a real API path because MLflow exempts health checks from Host validation."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    url = "http://127.0.0.1:5000/api/2.0/mlflow/experiments/get?experiment_id=0"
    for host, expected in (("tracking.mlflow.internal", 200), ("untrusted.invalid", 403)):
        request = urllib.request.Request(url, headers={"Host": host})
        try:
            with opener.open(request, timeout=5) as response:
                status = response.status
        except urllib.error.HTTPError as error:
            status = error.code
            error.close()
        if status != expected:
            raise ValueError("MLflow Host validation did not return the required API status")


def check_initial_deployment():
    preflight.check_networking()
    preflight.check_protected_files(Path("/etc/mlflow/proxy"))
    check_host_validation()
    configuration = json.loads(run(compose("config", "--format", "json")))
    if set(configuration["services"]) != {"proxy"}:
        raise ValueError("Only the separate proxy service may be deployed")
    proxy = configuration["services"]["proxy"]
    image = proxy["image"]
    if not re.fullmatch(r"nginx@sha256:[a-f0-9]{64}", image) or proxy.get("network_mode") != "host":
        raise ValueError("Expected the reviewed pinned Nginx image and host networking")
    run([*preflight.DOCKER, "image", "inspect", image, "--format", "{{.Id}}"])
    existing = run([*preflight.DOCKER, "ps", "--all", "--quiet", "--filter",
                    "label=com.docker.compose.project=azure_mlops_mlflow_proxy"])
    if existing or run(["ss", "-H", "-lnt", "sport = :443"]):
        raise ValueError("Initial deployment only: inspect the existing proxy/container or port-443 listener")
    print("PASS: read-only VM, protected files, Host validation, Compose, image, and free-port checks.")


def check_https():
    context = ssl.create_default_context(cafile="/etc/mlflow/proxy/ca.crt")
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}), urllib.request.HTTPSHandler(context=context),
    )
    for attempt in range(10):
        try:
            opener.open("https://tracking.mlflow.internal/api/2.0/mlflow/experiments/get?experiment_id=0", timeout=3)
        except urllib.error.HTTPError as error:
            status = error.code
            error.close()
            if status == 401:
                return
            raise ValueError("The HTTPS API must reject anonymous requests with 401") from None
        except (urllib.error.URLError, OSError):
            if attempt == 9:
                raise ValueError("Trusted HTTPS readiness check failed; inspect or roll back only the proxy") from None
            time.sleep(1)
        else:
            raise ValueError("The HTTPS API unexpectedly accepted an anonymous request")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--check", action="store_true", help="Read-only initial-install preflight (default)")
    actions.add_argument("--deploy", action="store_true", help="Explicitly validate Nginx and start only the proxy")
    actions.add_argument("--rollback", action="store_true", help="Explicitly stop/remove only the initial proxy container")
    arguments = parser.parse_args()
    if os.geteuid() != 0:
        raise ValueError("Run on the VM as root after staging the reviewed files")
    with open(__file__) as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if arguments.rollback:
            run(compose("stop", "proxy"))
            run(compose("rm", "--force", "proxy"))
            print("Proxy removed; existing MLflow, PostgreSQL, artifacts, and protected files retained.")
            return
        check_initial_deployment()
        if not arguments.deploy:
            return
        run(compose("run", "--rm", "--no-deps", "--pull", "never", "proxy", "-t"))
        run(compose("up", "--detach", "--no-deps", "--no-build", "--pull", "never", "proxy"))
        check_https()
        print("PASS: private proxy started, trusted TLS verified, anonymous API returned 401.")
        print("Authenticated AKS API and SDK checks remain required before enabling training.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        print("Proxy operation stopped (" + type(error).__name__ + "). No automatic cleanup was attempted.", file=sys.stderr)
        raise SystemExit(1)
