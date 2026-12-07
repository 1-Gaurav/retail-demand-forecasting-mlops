"""Small read-only API collector; no task execution, cloud writes, or Docker socket."""

import argparse
import base64
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import math
import os
from pathlib import Path
import re
import secrets
import ssl
import subprocess
import threading
import time
import urllib.request
import urllib.parse


SECRET_DIRECTORY = Path('/run/monitoring')
DAG_ID = 'sku_forecasting_pipeline'
RAY_METRICS = {
    'ray_node_cpu_utilization', 'ray_node_mem_used', 'ray_node_mem_total',
    'ray_resources', 'ray_cluster_idle_nodes',
}


def sample(name, value, **labels):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError('Metric must be finite')
    suffix = '{' + ','.join(f'{key}={json.dumps(str(item))}' for key, item in sorted(labels.items())) + '}' if labels else ''
    return f'{name}{suffix} {value}\n'


def quantity(value):
    """Convert Kubernetes CPU quantities to cores and memory quantities to bytes."""
    units = {'n': 1e-9, 'u': 1e-6, 'm': 1e-3, 'k': 1e3,
             'K': 1e3, 'M': 1e6, 'G': 1e9, 'T': 1e12, 'P': 1e15, 'E': 1e18,
             **{unit + 'i': 1024 ** power for power, unit in enumerate('KMGTPE', 1)}}
    match = re.fullmatch(r'([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)([a-zA-Z]*)', str(value))
    if not match:
        raise ValueError('Invalid Kubernetes quantity')
    return float(match[1]) * (units[match[2]] if match[2] else 1)


def pod_request(pod, resource):
    """Include init containers, restartable init sidecars, and Pod overhead."""
    spec = pod['spec']
    def request(container):
        return quantity(container.get('resources', {}).get('requests', {}).get(resource, '0'))
    running_sidecars = 0
    initialization_peak = 0
    for container in spec.get('initContainers', []):
        amount = request(container)
        if container.get('restartPolicy') == 'Always':
            running_sidecars += amount
            initialization_peak = max(initialization_peak, running_sidecars)
        else:
            initialization_peak = max(initialization_peak, running_sidecars + amount)
    steady = sum(request(container) for container in spec['containers']) + running_sidecars
    return max(steady, initialization_peak) + quantity(spec.get('overhead', {}).get(resource, '0'))


def http_json(url, *, body=None, headers=None, ca=None):
    handlers = [urllib.request.ProxyHandler({})]
    if ca:
        handlers.append(urllib.request.HTTPSHandler(context=ssl.create_default_context(cafile=ca)))
    request = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None,
                                     headers={'Content-Type': 'application/json', **(headers or {})})
    with urllib.request.build_opener(*handlers).open(request, timeout=5) as response:
        return json.loads(response.read(8 * 1024 * 1024))


def secret(name):
    return (SECRET_DIRECTORY / name).read_text().strip()


def airflow_metrics():
    base = 'http://airflow-api:8080'
    token = http_json(base + '/auth/token', body={
        'username': secret('airflow.username'), 'password': secret('airflow.password'),
    })['access_token']
    def get(path):
        return http_json(base + path, headers={'Authorization': 'Bearer ' + token})
    output = []
    health = get('/api/v2/monitor/health')
    for component in ['metadatabase', 'scheduler', 'dag_processor']:
        output.append(sample('mlops_airflow_component_healthy', health[component]['status'] == 'healthy', component=component))
    dag = get('/api/v2/dags/' + DAG_ID)
    output.append(sample('mlops_airflow_dag_paused', dag['is_paused']))
    runs = get(f'/api/v2/dags/{DAG_ID}/dagRuns?limit=1&order_by=-run_after')['dag_runs']
    output.append(sample('mlops_airflow_has_run', bool(runs)))
    if runs:
        run = runs[0]
        output.append(sample('mlops_airflow_latest_run_state', 1, state=run['state']))
        output.append(sample('mlops_airflow_latest_run_success', run['state'] == 'success'))
        if run.get('end_date'):
            output.append(sample('mlops_airflow_latest_run_end_seconds', datetime.fromisoformat(run['end_date']).timestamp()))
        run_path = urllib.parse.quote(run['dag_run_id'], safe='')
        tasks = get(f'/api/v2/dags/{DAG_ID}/dagRuns/{run_path}/taskInstances')['task_instances']
        for task in tasks:
            output.append(sample('mlops_airflow_task_state', 1, task=task['task_id'], state=task['state'] or 'none'))
            output.append(sample('mlops_airflow_task_success', task['state'] == 'success', task=task['task_id']))
            if task.get('duration') is not None:
                output.append(sample('mlops_airflow_task_duration_seconds', task['duration'], task=task['task_id']))
    return ''.join(output)


def mlflow_metrics():
    base = os.environ.get('MLFLOW_TRACKING_URI', 'https://tracking.mlflow.internal')
    if base != 'https://tracking.mlflow.internal':
        raise ValueError('Use the existing private HTTPS endpoint')
    token = base64.b64encode((secret('mlflow.username') + ':' + secret('mlflow.password')).encode()).decode()
    def get(path):
        return http_json(base + path, headers={'Authorization': 'Basic ' + token},
                         ca=str(SECRET_DIRECTORY / 'mlflow-ca.crt'))
    experiment = get('/api/2.0/mlflow/experiments/get-by-name?experiment_name=sku-sales-forecasting')['experiment']
    candidate = get('/api/2.0/mlflow/registered-models/alias?name=sku_sales_SKU_001&alias=candidate')['model_version']
    return (sample('mlops_mlflow_experiment_active', experiment['lifecycle_stage'] == 'active')
            + sample('mlops_mlflow_candidate_ready', candidate['status'] == 'READY')
            + sample('mlops_mlflow_candidate_version', candidate['version']))


def kubernetes_get(path):
    result = subprocess.run([
        'kubectl', '--context', os.environ.get('MLOPS_KUBERNETES_CONTEXT', 'aks-azure-mlops'),
        '--request-timeout=5s', '--cache-dir=/tmp/kube-cache', 'get', '--raw', path,
    ], capture_output=True, text=True, check=True, timeout=8)
    return result.stdout


def kubernetes_metrics():
    nodes = json.loads(kubernetes_get('/api/v1/nodes'))['items']
    pods = json.loads(kubernetes_get('/api/v1/pods'))['items']
    usage = {item['metadata']['name']: item['usage'] for item in
             json.loads(kubernetes_get('/apis/metrics.k8s.io/v1beta1/nodes'))['items']}
    output = []
    for node in nodes:
        name = node['metadata']['name']
        active = [pod for pod in pods if pod['spec'].get('nodeName') == name
                  and pod['status']['phase'] not in {'Succeeded', 'Failed'}]
        ready = any(item['type'] == 'Ready' and item['status'] == 'True' for item in node['status']['conditions'])
        output.append(sample('mlops_kubernetes_node_ready', ready, node=name))
        for resource in ['cpu', 'memory']:
            allocatable = quantity(node['status']['allocatable'][resource])
            reserved = sum(pod_request(pod, resource) for pod in active)
            for metric, value in [('allocatable', allocatable), ('requested', reserved), ('headroom', allocatable - reserved)]:
                output.append(sample(f'mlops_kubernetes_{resource}_{metric}', value, node=name))
            if name in usage:
                output.append(sample(f'mlops_kubernetes_{resource}_usage', quantity(usage[name][resource]), node=name))
    return ''.join(output)


def ray_metrics():
    namespace = os.environ.get('MLOPS_KUBERNETES_NAMESPACE', 'default')
    pods = json.loads(kubernetes_get(f'/api/v1/namespaces/{namespace}/pods?labelSelector=ray.io%2Fcluster%3Dmlops-ray'))['items']
    output = []
    if not pods:
        raise ValueError('Ray Pods missing')
    for pod in pods:
        name = pod['metadata']['name']
        ready = any(item['type'] == 'Ready' and item['status'] == 'True' for item in pod['status'].get('conditions', []))
        output.append(sample('mlops_ray_pod_ready', ready, pod=name))
        if not ready:
            continue
        text = kubernetes_get(f'/api/v1/namespaces/{namespace}/pods/{name}:8080/proxy/metrics')
        count = 0
        for line in text.splitlines():
            match = re.fullmatch(r'([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{(.*)\})?\s+([^\s]+)', line)
            if not match or match[1] not in RAY_METRICS or not math.isfinite(float(match[3])):
                continue
            labels = (match[2] + ',' if match[2] else '') + 'monitoring_pod=' + json.dumps(name)
            output.append(f'{match[1]}{{{labels}}} {match[3]}\n')
            count += 1
            if count >= 200:
                break
        if not count:
            raise ValueError('Ray native metrics missing')
    return ''.join(output)


def host_metrics():
    memory = {line.split(':')[0]: int(line.split()[1]) * 1024 for line in Path('/host/meminfo').read_text().splitlines()}
    output = [sample('mlops_host_' + name, memory[key]) for name, key in [
        ('memory_available_bytes', 'MemAvailable'), ('memory_total_bytes', 'MemTotal'),
        ('swap_free_bytes', 'SwapFree'), ('swap_total_bytes', 'SwapTotal')]]
    output.append(sample('mlops_host_load1', Path('/host/loadavg').read_text().split()[0]))
    output.append(sample('mlops_host_cpu_count', os.cpu_count()))
    disk = os.statvfs(__file__)
    output.append(sample('mlops_host_disk_available_bytes', disk.f_bavail * disk.f_frsize))
    return ''.join(output)


def prepare_secrets():
    directory = Path('.monitoring')
    directory.mkdir(mode=0o700, exist_ok=True)
    if directory.is_symlink() or directory.stat().st_uid != os.getuid() or directory.stat().st_mode & 0o077:
        raise ValueError('Monitoring directory must be owned by you with mode 0700')
    values = dict(line.split('=', 1) for line in Path('.env.airflow.local').read_text().splitlines() if '=' in line and not line.startswith('#'))
    for name, value in [('airflow.username', values['AIRFLOW_ADMIN_USERNAME']),
                        ('airflow.password', values['AIRFLOW_ADMIN_PASSWORD']),
                        ('grafana.password', secrets.token_urlsafe(32))]:
        path = directory / name
        if path.exists():
            if path.is_symlink() or path.stat().st_uid != os.getuid() or path.stat().st_mode & 0o077:
                raise ValueError('Existing credential file has unsafe permissions')
            continue
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, 'w') as stream:
            stream.write(value)
    data_directory = directory / 'grafana_data'
    data_directory.mkdir(mode=0o700, exist_ok=True)
    if data_directory.is_symlink() or data_directory.stat().st_uid != os.getuid() or data_directory.stat().st_mode & 0o077:
        raise ValueError('Grafana data directory must be owned by you with mode 0700')
    print('Prepared private local monitoring files; existing credentials preserved')


def collect_once():
    output = []
    for source, collect in [('airflow', airflow_metrics), ('mlflow', mlflow_metrics),
                            ('kubernetes', kubernetes_metrics), ('ray', ray_metrics), ('host', host_metrics)]:
        try:
            values = collect()
        except Exception:
            # Exception text can contain URLs, headers, or credential material.
            output.append(sample('mlops_source_up', 0, source=source))
        else:
            output.extend([values, sample('mlops_source_up', 1, source=source)])
    output.append(sample('mlops_collection_timestamp_seconds', time.time()))
    return ''.join(output)


def serve():
    snapshot = b''
    def poll():
        nonlocal snapshot
        while True:
            snapshot = collect_once().encode()
            time.sleep(max(30, int(os.environ.get('MONITORING_INTERVAL_SECONDS', '60'))))
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != '/metrics':
                self.send_error(404)
                return
            payload = snapshot
            self.send_response(200 if payload else 503)
            self.send_header('Content-Type', 'text/plain; version=0.0.4; charset=utf-8')
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass
    threading.Thread(target=poll, daemon=True).start()
    HTTPServer(('0.0.0.0', 9108), Handler).serve_forever()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-secrets', action='store_true')
    parser.add_argument('--once', action='store_true', help='Read-only snapshot; does not start a server')
    args = parser.parse_args()
    if args.prepare_secrets:
        prepare_secrets()
    elif args.once:
        print(collect_once(), end='')
    else:
        serve()
