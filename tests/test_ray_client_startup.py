"""Regression probes for Ray Client's head-side fork crash; never train models."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUN_LOCAL_PROBES = os.environ.get("MLOPS_TEST_RAY_CLIENT_STARTUP") == "1"


def get_head_environment():
    manifest = yaml.safe_load((PROJECT_ROOT / "k8s/ray-cluster-aks.yaml").read_text())
    container = manifest["spec"]["headGroupSpec"]["template"]["spec"]["containers"][0]
    return {entry["name"]: entry["value"] for entry in container["env"]}


def test_fork_setting_is_scoped_to_the_ray_head():
    assert get_head_environment()["GRPC_ENABLE_FORK_SUPPORT"] == "false"
    manifest = yaml.safe_load((PROJECT_ROOT / "k8s/ray-cluster-aks.yaml").read_text())
    for group in manifest["spec"]["workerGroupSpecs"]:
        for container in group["template"]["spec"]["containers"]:
            assert "GRPC_ENABLE_FORK_SUPPORT" not in {
                entry["name"] for entry in container["env"]
            }


def test_local_compose_disables_grpc_fork_support_only_on_ray_head():
    compose = yaml.safe_load((PROJECT_ROOT / "compose.local.yaml").read_text())
    services = compose["services"]
    assert services["ray"]["environment"]["GRPC_ENABLE_FORK_SUPPORT"] == "false"
    assert all("GRPC_ENABLE_FORK_SUPPORT" not in service.get("environment", {})
               for name, service in services.items() if name != "ray")


def run_spawn_probe():
    from concurrent.futures import ThreadPoolExecutor
    import json
    import os
    import subprocess
    import sys

    import grpc
    from ray._private.services import start_ray_process

    results = []

    def spawn(request, context):
        process = start_ray_process(
            [sys.executable, "-c", "pass"], "ray_client_server", fate_share=False,
            stdout_file=subprocess.DEVNULL, stderr_file=subprocess.DEVNULL,
        ).process
        try:
            results.append(process.wait(timeout=5))
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            results.append("timeout")
        return b"done"

    server = grpc.server(ThreadPoolExecutor(max_workers=4))
    server.add_generic_rpc_handlers((grpc.method_handlers_generic_handler(
        "probe", {"spawn": grpc.unary_unary_rpc_method_handler(spawn)}
    ),))
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    try:
        with grpc.insecure_channel(f"127.0.0.1:{port}") as channel:
            call = channel.unary_unary("/probe/spawn")
            for _ in range(int(os.environ.get("MLOPS_RAY_SPAWN_ATTEMPTS", "200"))):
                call(b"", timeout=10)
    finally:
        server.stop(0).wait()
    print(json.dumps({"attempts": len(results), "failures": [code for code in results if code != 0]}))


def run_connection_probe():
    import hashlib
    import json
    import os
    from pathlib import Path
    import subprocess
    import sys
    import tempfile
    import time

    import ray

    root = Path(os.environ["MLOPS_RAY_SOURCE_ROOT"])
    attempts = int(os.environ.get("MLOPS_RAY_CONNECTION_ATTEMPTS", "10"))
    os.environ["TIMEOUT_FOR_SPECIFIC_SERVER_S"] = "5"
    os.environ["RAY_USAGE_STATS_ENABLED"] = "0"
    # Never inherit an address pointing to an existing cluster.
    os.environ.pop("RAY_ADDRESS", None)
    directory = Path(tempfile.mkdtemp(prefix="ray-client-regression-"))
    with (directory / "head.log").open("w") as head_log:
        head = subprocess.Popen([
            sys.executable, "-m", "ray.scripts.scripts", "start", "--head", "--block",
            "--node-ip-address=127.0.0.1", "--dashboard-host=127.0.0.1",
            "--include-dashboard=true", "--num-cpus=1", "--port=6379",
            "--object-store-memory=268435456", "--memory=402653184",
            "--ray-client-server-port=10001", "--disable-usage-stats",
            "--temp-dir=" + str(directory / "ray"),
        ], stdout=head_log, stderr=subprocess.STDOUT)
        try:
            for _ in range(120):
                if head.poll() is not None:
                    raise RuntimeError((directory / "head.log").read_text())
                if "Ray runtime started." in (directory / "head.log").read_text():
                    break
                time.sleep(1)
            else:
                raise TimeoutError("Disposable local head did not start")

            def inspect_imports():
                import hashlib
                import importlib
                from pathlib import Path

                result = {}
                for name in ("train_model", "src.train_model", "mlflow_tracking"):
                    path = Path(importlib.import_module(name).__file__).resolve()
                    assert "runtime_resources/working_dir_files" in str(path)
                    result[name] = hashlib.sha256(path.read_bytes()).hexdigest()
                return result

            expected = {
                name: hashlib.sha256((root / "src" / filename).read_bytes()).hexdigest()
                for name, filename in (("train_model", "train_model.py"),
                                       ("src.train_model", "train_model.py"),
                                       ("mlflow_tracking", "mlflow_tracking.py"))
            }
            for _ in range(attempts):
                try:
                    ray.init(address="ray://127.0.0.1:10001", logging_level="ERROR",
                             runtime_env={
                                 "working_dir": str(root),
                                 "excludes": ["/" + path.name for path in root.iterdir()
                                              if path.name != "src"] + ["**/__pycache__/", "**/*.pyc"],
                                 "env_vars": {"PYTHONPATH": "src"},
                             })
                    assert ray.get(ray.remote(inspect_imports).remote(), timeout=30) == expected
                finally:
                    ray.shutdown()
            events = Path("/sys/fs/cgroup/memory.events")
            if events.exists():
                assert "oom_kill 0" in events.read_text()
            print(json.dumps({"connections": attempts, "remote_import_checks": attempts}))
        finally:
            head.terminate()
            try:
                head.wait(timeout=10)
            except subprocess.TimeoutExpired:
                head.kill()
                head.wait()


@pytest.mark.skipif(not RUN_LOCAL_PROBES, reason="Opt-in probes require an isolated local Docker container")
@pytest.mark.parametrize("probe", [run_spawn_probe, run_connection_probe], ids=["busy-grpc-spawn", "connections-and-imports"])
def test_head_starts_clients_without_native_crashes(probe):
    environment = {**os.environ,
                   "GRPC_ENABLE_FORK_SUPPORT": get_head_environment()["GRPC_ENABLE_FORK_SUPPORT"],
                   "MLOPS_RAY_SOURCE_ROOT": str(PROJECT_ROOT),
                   "PYTHONDONTWRITEBYTECODE": "1"}
    result = subprocess.run(
        [sys.executable, "-B", "-c",
         "import runpy, sys; runpy.run_path(sys.argv[1])[sys.argv[2]]()",
         str(Path(__file__).resolve()), probe.__name__],
        env=environment, capture_output=True, text=True, timeout=600,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(result.stdout.strip().splitlines()[-1])
    if probe is run_spawn_probe:
        assert report["attempts"] > 0
        assert report["failures"] == []
    else:
        assert report["connections"] > 0
        assert report["remote_import_checks"] == report["connections"]
