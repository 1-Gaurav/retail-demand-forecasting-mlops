"""Offline checks for the Airflow AKS draft; never contact Azure or run tasks."""

from pathlib import Path

import pytest
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def resources():
    documents = list(yaml.safe_load_all((PROJECT_ROOT / "k8s/airflow-aks.yaml").read_text()))
    result = {(item["kind"], item["metadata"]["name"]): item for item in documents}
    assert len(result) == len(documents)
    assert all(item["metadata"]["namespace"] == "default" for item in documents)
    return result


@pytest.fixture(scope="module")
def pod(resources):
    return resources["Deployment", "airflow"]["spec"]["template"]["spec"]


def test_only_required_resources_are_prepared(resources):
    assert set(resources) == {
        ("ServiceAccount", "airflow-sa"), ("Role", "airflow-training-jobs"),
        ("RoleBinding", "airflow-training-jobs"), ("ConfigMap", "airflow-config"),
        ("PersistentVolumeClaim", "airflow-workspace"), ("Service", "airflow-api"),
        ("Deployment", "airflow"),
    }


def test_one_scheduler_and_shared_workspace_cannot_overlap_during_rollout(resources, pod):
    deployment = resources["Deployment", "airflow"]["spec"]
    assert deployment["replicas"] == 1
    assert deployment["strategy"] == {"type": "Recreate"}
    assert {item["name"] for item in pod["containers"]} == {"api-server", "scheduler", "dag-processor"}
    claim = resources["PersistentVolumeClaim", "airflow-workspace"]["spec"]
    assert claim["accessModes"] == ["ReadWriteOnce"]
    assert claim["storageClassName"] == "managed-csi"
    for container in pod["containers"]:
        mounts = {item["mountPath"]: item for item in container["volumeMounts"]}
        for folder, subpath in [("/opt/airflow/project/data", "data"),
                                ("/opt/airflow/project/results", "results"),
                                ("/opt/airflow/logs", "logs")]:
            assert mounts[folder]["name"] == "workspace"
            assert mounts[folder]["subPath"] == subpath


def test_metadata_initialization_reuses_helper_without_database_administration(pod):
    assert len(pod["initContainers"]) == 1
    initialization = pod["initContainers"][0]
    script = initialization["args"][0]
    assert "exec python scripts/airflow_runtime.py initialize" in script
    assert "prepare-database" not in script
    assert "mkdir -p /workspace/data /workspace/results /workspace/logs" in script
    assert {item["secretRef"]["name"] for item in initialization["envFrom"] if "secretRef" in item} == {
        "airflow-runtime", "airflow-admin",
    }
    for container in pod["containers"]:
        assert container["command"] == ["python", "scripts/airflow_runtime.py", container["name"]]
        assert {item["secretRef"]["name"] for item in container["envFrom"] if "secretRef" in item} == {"airflow-runtime"}
        assert not any(item["name"].startswith(("PGPASSWORD", "AIRFLOW_ADMIN")) for item in container.get("env", []))


def test_existing_image_and_job_template_are_preserved(pod):
    expected = "mlopsacr1793019684.azurecr.io/azure-mlops-airflow:3.1.2-local-validated-20261029"
    assert all(container["image"] == expected for container in pod["containers"] + pod["initContainers"])
    assert all(container["imagePullPolicy"] == "IfNotPresent" for container in pod["containers"] + pod["initContainers"])
    assert not any("train_parallel" in str(container.get("command", [])) for container in pod["containers"])


def test_config_keeps_local_executor_paused_and_verified_tls(resources):
    config = resources["ConfigMap", "airflow-config"]["data"]
    assert all(isinstance(value, str) for value in config.values())
    assert config["AIRFLOW__CORE__EXECUTOR"] == "LocalExecutor"
    assert config["AIRFLOW__CORE__DAGS_ARE_PAUSED_AT_CREATION"] == "True"
    assert config["AIRFLOW__CORE__LOAD_EXAMPLES"] == "False"
    assert config["AIRFLOW__CORE__PARALLELISM"] == "1"
    assert config["PGSSLROOTCERT"] == "/etc/airflow-db-ca/ca.crt"
    assert config["MLFLOW_TRACKING_INSECURE_TLS"] == "false"
    assert config["MLFLOW_TRACKING_URI"] == config["MLFLOW_REGISTRY_URI"] == "https://tracking.mlflow.internal"
    assert "MLOPS_KUBERNETES_CONTEXT" not in config
    assert not any(name in config for name in ("AIRFLOW__DATABASE__SQL_ALCHEMY_CONN",
                                               "AIRFLOW__DATABASE__SQL_ALCHEMY_CONN_ASYNC",
                                               "AIRFLOW__CORE__FERNET_KEY", "AIRFLOW_ADMIN_PASSWORD"))


def test_rbac_is_namespaced_and_does_not_expand_ray_permissions(resources, pod):
    assert pod["serviceAccountName"] == "airflow-sa"
    binding = resources["RoleBinding", "airflow-training-jobs"]
    assert binding["subjects"] == [{"kind": "ServiceAccount", "name": "airflow-sa", "namespace": "default"}]
    assert binding["roleRef"]["kind"] == "Role"
    rules = resources["Role", "airflow-training-jobs"]["rules"]
    assert rules == [
        {"apiGroups": ["batch"], "resources": ["jobs"], "verbs": ["create", "get"]},
        {"apiGroups": [""], "resources": ["pods"], "verbs": ["get", "list"]},
        {"apiGroups": [""], "resources": ["pods/log"], "verbs": ["get"]},
    ]


def test_workload_identity_is_separate_from_training_service_account(resources):
    deployment = resources["Deployment", "airflow"]
    assert deployment["spec"]["template"]["metadata"]["labels"]["azure.workload.identity/use"] == "true"
    service_account = resources["ServiceAccount", "airflow-sa"]
    assert service_account["metadata"]["annotations"]["azure.workload.identity/client-id"]


def test_api_is_private_and_execution_api_points_to_its_service(resources):
    service = resources["Service", "airflow-api"]["spec"]
    assert service["type"] == "ClusterIP"
    assert service["selector"] == {"app": "airflow"}
    assert service["ports"] == [{"name": "api", "port": 8080, "targetPort": "api"}]
    assert resources["ConfigMap", "airflow-config"]["data"]["AIRFLOW__CORE__EXECUTION_API_SERVER_URL"] == (
        "http://airflow-api.default.svc.cluster.local:8080/execution/"
    )


def test_ca_mounts_and_existing_mlflow_credentials_reach_task_runner(pod):
    volumes = {item["name"]: item for item in pod["volumes"]}
    assert volumes["database-ca"]["configMap"]["name"] == "airflow-db-ca"
    assert volumes["mlflow-ca"]["configMap"]["name"] == "mlflow-private-ca"
    scheduler = next(item for item in pod["containers"] if item["name"] == "scheduler")
    credentials = {item["name"]: item["valueFrom"]["secretKeyRef"] for item in scheduler["env"]}
    assert credentials == {
        "MLFLOW_TRACKING_USERNAME": {"name": "mlflow-proxy-auth", "key": "username"},
        "MLFLOW_TRACKING_PASSWORD": {"name": "mlflow-proxy-auth", "key": "password"},
    }
    for container in pod["containers"]:
        ca_mounts = [item for item in container["volumeMounts"] if item["name"] in ("database-ca", "mlflow-ca")]
        assert len(ca_mounts) == 2
        assert all(item["readOnly"] for item in ca_mounts)


def test_readiness_checks_component_state_instead_of_only_http_success(pod):
    containers = {item["name"]: item for item in pod["containers"]}
    api_check = containers["api-server"]["readinessProbe"]["exec"]["command"][-1]
    assert "['metadatabase']['status'] == 'healthy'" in api_check
    assert containers["scheduler"]["livenessProbe"]["httpGet"]["path"] == "/health"
    assert containers["dag-processor"]["livenessProbe"]["exec"]["command"] == [
        "airflow", "jobs", "check", "--job-type", "DagProcessorJob", "--local",
    ]
    for container in containers.values():
        assert all(probe in container for probe in ("startupProbe", "readinessProbe", "livenessProbe"))


def test_resource_requests_are_explicit_and_total_includes_all_components(pod):
    containers = pod["containers"]
    assert sum(int(item["resources"]["requests"]["cpu"].removesuffix("m")) for item in containers) == 600
    memory = {item["name"]: item["resources"]["requests"]["memory"] for item in containers}
    assert memory == {"api-server": "768Mi", "scheduler": "1Gi", "dag-processor": "512Mi"}
    for container in containers + pod["initContainers"]:
        assert set(container["resources"]) == {"requests", "limits"}
        assert container["securityContext"]["allowPrivilegeEscalation"] is False
        assert container["securityContext"]["capabilities"]["drop"] == ["ALL"]
    assert pod["securityContext"]["runAsNonRoot"] is True
