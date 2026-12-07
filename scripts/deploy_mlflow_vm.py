"""Check or explicitly deploy the cloud stack on the VM, without printing secrets."""

import argparse
import fcntl
import os
from pathlib import Path
import secrets
import stat
import subprocess
import sys


PROJECT_DIRECTORY = Path(__file__).resolve().parents[1]
DATA_MOUNT = Path("/mnt/postgres-data")
DATA_DIRECTORY = DATA_MOUNT / "postgresql"
ENVIRONMENT_FILE = Path("/etc/mlflow/mlflow.env")
DOCKER_ENVIRONMENT = {"PATH": os.defpath, "DOCKER_CONFIG": "/root/.docker"}
DOCKER_COMMAND = ["docker", "--host", "unix:///var/run/docker.sock"]


def validate_data_directory(mount_path, data_path):
    """Refuse an absent disk, redirected path, or incompatible existing database."""
    if mount_path.is_symlink() or not os.path.ismount(mount_path):
        raise ValueError("The PostgreSQL data disk must already be mounted at /mnt/postgres-data.")
    if data_path.is_symlink() or not data_path.is_dir():
        raise ValueError("The existing PostgreSQL directory must be a real directory.")
    if data_path.resolve() != mount_path.resolve() / "postgresql":
        raise ValueError("The PostgreSQL directory must be directly on the mounted data disk.")
    version_file = data_path / "PG_VERSION"
    if version_file.exists() or version_file.is_symlink():
        if version_file.is_symlink() or not version_file.is_file():
            raise ValueError("PG_VERSION must be a regular file.")
        if version_file.read_text().strip() != "16":
            raise ValueError("Existing PostgreSQL data is not version 16; no upgrade will be attempted.")
        if not (data_path / "global" / "pg_control").is_file():
            raise ValueError("Existing PostgreSQL data is incomplete; inspect it before deployment.")
        return True
    if any(data_path.iterdir()):
        raise ValueError("The data directory is nonempty without PG_VERSION; inspect it manually.")
    return False


def prepare_environment(environment_file, database_exists, deploy):
    """Create credentials once for a new database, or preserve the existing file."""
    if environment_file.parent.exists():
        parent_status = environment_file.parent.stat()
        if (
            environment_file.parent.is_symlink()
            or parent_status.st_uid != os.geteuid()
            or stat.S_IMODE(parent_status.st_mode) & 0o022
        ):
            raise ValueError("The cloud configuration directory must be root-owned and not writable by others.")
    if environment_file.is_symlink():
        raise ValueError("The cloud environment file must not be a symlink.")
    if environment_file.exists():
        file_status = environment_file.stat()
        if (
            not stat.S_ISREG(file_status.st_mode)
            or file_status.st_uid != os.geteuid()
            or stat.S_IMODE(file_status.st_mode) != 0o600
        ):
            raise ValueError("The cloud environment file must be root-owned with mode 0600.")
        return
    if database_exists:
        raise ValueError("Existing database: securely restore its matching credentials; none were generated.")
    if not deploy:
        raise ValueError("No cloud environment file exists. Explicit --deploy can initialize a new database.")

    environment_file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    # Link a complete temporary file into place without overwriting an existing secret file.
    temporary_file = environment_file.with_name(".mlflow.env." + secrets.token_hex(8))
    descriptor = os.open(temporary_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "w") as stream:
            stream.write("POSTGRES_DB=mlflow\nPOSTGRES_USER=mlflow\n")
            stream.write("POSTGRES_PASSWORD=" + secrets.token_hex(32) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary_file, environment_file)
    finally:
        temporary_file.unlink(missing_ok=True)


def run_command(command, timeout=60):
    """Suppress tool output because Compose errors can include interpolated secrets."""
    result = subprocess.run(
        command, env=DOCKER_ENVIRONMENT, capture_output=True, text=True, timeout=timeout,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(
            "Docker command failed (exit " + str(result.returncode)
            + "): " + " ".join(command) + ". Output suppressed to protect credentials."
        )


def compose_command(*arguments):
    return [
        *DOCKER_COMMAND, "compose",
        "--project-directory", str(PROJECT_DIRECTORY),
        "--project-name", "azure_mlops_mlflow_cloud",
        "--env-file", str(ENVIRONMENT_FILE),
        "-f", str(PROJECT_DIRECTORY / "compose.mlflow.cloud.yaml"),
        *arguments,
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deploy", action="store_true", help="Explicitly pull, build, and start services")
    parser.add_argument("--check", action="store_true", help="Read-only VM preflight (the default)")
    arguments = parser.parse_args()
    if arguments.deploy and arguments.check:
        parser.error("Choose either --check or --deploy")
    if os.geteuid() != 0:
        raise ValueError("Run this VM script as root, for example through Azure Run Command.")

    # Lock the script itself so checks and deployments cannot race, without creating a lock file.
    with open(__file__) as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name in ("compose.mlflow.cloud.yaml", "Dockerfile.mlflow.cloud", ".dockerignore"):
            if not (PROJECT_DIRECTORY / name).is_file():
                raise ValueError("Missing reviewed deployment file: " + name)
        database_exists = validate_data_directory(DATA_MOUNT, DATA_DIRECTORY)
        run_command([*DOCKER_COMMAND, "info", "--format", "{{.ServerVersion}}"])
        run_command([*DOCKER_COMMAND, "compose", "version"])
        prepare_environment(ENVIRONMENT_FILE, database_exists, arguments.deploy)
        run_command(compose_command("config", "--quiet"))
        print("VM mount, database version, protected environment, Docker, and Compose checks passed.", flush=True)
        if not arguments.deploy:
            return

        print("Pulling PostgreSQL and building MLflow; containers have not been started yet.", flush=True)
        run_command(compose_command("pull", "postgres"), timeout=600)
        run_command(compose_command("build", "mlflow"), timeout=1800)
        # Recheck the disk immediately before starting; never create a missing bind directory.
        validate_data_directory(DATA_MOUNT, DATA_DIRECTORY)
        run_command(
            compose_command("up", "--detach", "--no-build", "--pull", "never", "--wait", "--wait-timeout", "240"),
            timeout=300,
        )
        print("Both services are healthy. MLflow is bound to VM loopback only; HTTPS/auth is future work.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        # TimeoutExpired includes only our nonsecret command arguments, not captured tool output.
        print("MLflow deployment stopped: " + str(error), file=sys.stderr)
        sys.exit(1)
