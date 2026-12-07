"""Local monitoring tests: no servers, cloud requests, or training."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from scripts import monitoring_collector as collector

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('value,expected', [('90m', .09), ('807000000n', .807), ('2Gi', 2147483648), ('512Mi', 536870912), ('1e3', 1000)])
def test_kubernetes_quantities(value, expected):
    assert collector.quantity(value) == pytest.approx(expected)


def test_pod_requests_account_for_init_sidecars_and_overhead():
    pod = {'spec': {'containers': [{'resources': {'requests': {'cpu': '100m'}}}],
                    'initContainers': [
                        {'restartPolicy': 'Always', 'resources': {'requests': {'cpu': '20m'}}},
                        {'resources': {'requests': {'cpu': '200m'}}}],
                    'overhead': {'cpu': '5m'}}}
    assert collector.pod_request(pod, 'cpu') == pytest.approx(.225)


def test_completed_pods_do_not_reduce_node_headroom(monkeypatch):
    node = {'metadata': {'name': 'node'}, 'status': {'allocatable': {'cpu': '1900m', 'memory': '2Gi'},
            'conditions': [{'type': 'Ready', 'status': 'True'}]}}
    active = {'spec': {'nodeName': 'node', 'containers': [{'resources': {'requests': {'cpu': '1802m', 'memory': '1Gi'}}}]}, 'status': {'phase': 'Running'}}
    completed = {**active, 'status': {'phase': 'Succeeded'}}
    responses = [{'items': [node]}, {'items': [active, completed]}, {'items': [{'metadata': {'name': 'node'}, 'usage': {'cpu': '500m', 'memory': '1Gi'}}]}]
    monkeypatch.setattr(collector, 'kubernetes_get', Mock(side_effect=[json.dumps(item) for item in responses]))
    output = collector.kubernetes_metrics()
    line = next(line for line in output.splitlines() if line.startswith('mlops_kubernetes_cpu_headroom'))
    assert float(line.split()[-1]) == pytest.approx(.098)


def test_collection_failure_is_visible_without_stale_or_secret_values(monkeypatch):
    for name in ['airflow_metrics', 'mlflow_metrics', 'kubernetes_metrics', 'ray_metrics', 'host_metrics']:
        monkeypatch.setattr(collector, name, Mock(side_effect=RuntimeError('secret-password')))
    text = collector.collect_once()
    assert text.count('mlops_source_up') == 5
    assert 'secret-password' not in text
    assert all(line.endswith('0.0') for line in text.splitlines() if line.startswith('mlops_source_up'))


def test_kubectl_is_get_only_and_timeout_bounded(monkeypatch):
    run = Mock(return_value=Mock(stdout='{}'))
    monkeypatch.setattr(collector.subprocess, 'run', run)
    collector.kubernetes_get('/api/v1/nodes')
    command = run.call_args.args[0]
    assert command[-3:] == ['get', '--raw', '/api/v1/nodes']
    assert run.call_args.kwargs['timeout'] == 8


def test_airflow_only_reads_latest_run_and_tasks(monkeypatch):
    monkeypatch.setattr(collector, 'secret', lambda name: 'test-only')
    responses = [
        {'access_token': 'test-token'},
        {key: {'status': 'healthy'} for key in ['metadatabase', 'scheduler', 'dag_processor']},
        {'is_paused': True},
        {'dag_runs': [{'dag_run_id': 'manual__existing', 'state': 'success', 'end_date': None}]},
        {'task_instances': [{'task_id': 'verify_results', 'state': 'success', 'duration': 2.5}]},
    ]
    request = Mock(side_effect=responses)
    monkeypatch.setattr(collector, 'http_json', request)
    text = collector.airflow_metrics()
    assert 'mlops_airflow_task_duration_seconds{task="verify_results"} 2.5' in text
    assert request.call_args_list[0].args[0].endswith('/auth/token')
    assert all('body' not in call.kwargs for call in request.call_args_list[1:])
    assert all('clearTaskInstances' not in call.args[0] for call in request.call_args_list)


def test_ray_only_forwards_selected_native_metrics(monkeypatch):
    pods = {'items': [{'metadata': {'name': 'head'}, 'status': {'conditions': [{'type': 'Ready', 'status': 'True'}]}}]}
    text = 'ray_node_mem_used{ip="private"} 123\nunknown_metric 99\nray_resources{Name="CPU",State="AVAILABLE"} 1\n'
    monkeypatch.setattr(collector, 'kubernetes_get', Mock(side_effect=[json.dumps(pods), text]))
    result = collector.ray_metrics()
    assert 'unknown_metric' not in result
    assert 'monitoring_pod="head"' in result


def test_prepare_preserves_credentials_and_uses_private_files(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    Path('.env.airflow.local').write_text('AIRFLOW_ADMIN_USERNAME=test-user\nAIRFLOW_ADMIN_PASSWORD=test-password\n')
    collector.prepare_secrets()
    original = Path('.monitoring/grafana.password').read_bytes()
    collector.prepare_secrets()
    assert Path('.monitoring/grafana.password').read_bytes() == original
    assert Path('.monitoring/grafana.password').stat().st_mode & 0o777 == 0o600
    assert Path('.monitoring/airflow.password').read_text() == 'test-password'


def test_compose_is_local_limited_and_never_mounts_docker_socket():
    compose = yaml.safe_load((ROOT / 'compose.monitoring.local.yaml').read_text())
    assert set(compose['services']) == {'collector', 'prometheus', 'grafana'}
    for service in compose['services'].values():
        assert service['read_only'] is True
        assert service['mem_limit'] and service['cpus']
        assert service['restart'] == 'no'
        assert all(port.startswith('127.0.0.1:') for port in service.get('ports', []))
        assert not any('docker.sock' in volume or '/run/azure-login' in volume for volume in service.get('volumes', []))
    assert 'ports' not in compose['services']['collector']
    assert compose['networks']['monitoring']['internal'] is True
    assert not compose['services']['grafana']['image'].endswith(':latest')
    assert '--storage.tsdb.retention.time=2d' in compose['services']['prometheus']['command']


@pytest.mark.parametrize('service', ['collector', 'grafana'])
def test_tmpfs_options_are_one_absolute_mount(service):
    compose = yaml.safe_load((ROOT / 'compose.monitoring.local.yaml').read_text())
    assert compose['services'][service]['tmpfs'] == [
        '/tmp:rw,nosuid,nodev,size=32m,mode=1777',
    ]


def test_ui_ports_have_a_publishable_bridge_but_collector_stays_private():
    compose = yaml.safe_load((ROOT / 'compose.monitoring.local.yaml').read_text())
    assert compose['networks']['frontend']['internal'] is False
    assert compose['networks']['frontend']['driver_opts'][
        'com.docker.network.bridge.host_binding_ipv4'
    ] == '127.0.0.1'
    for name, port in [('prometheus', 9090), ('grafana', 3000)]:
        service = compose['services'][name]
        assert service['ports'] == [f'127.0.0.1:{port}:{port}']
        assert set(service['networks']) == {'monitoring', 'frontend'}
    assert 'frontend' not in compose['services']['collector']['networks']
    assert 'ports' not in compose['services']['collector']


def test_provisioned_dashboard_queries_known_metrics_and_datasource():
    dashboard = json.loads((ROOT / 'monitoring/grafana/mlops_overview.json').read_text())
    panels = [panel for panel in dashboard['panels'] if panel['type'] != 'row']
    assert len({panel['id'] for panel in dashboard['panels']}) == len(dashboard['panels'])
    for panel in panels:
        assert panel['datasource']['uid'] == 'mlops_prometheus'
        assert all(target['expr'] for target in panel['targets'])
    config = yaml.safe_load((ROOT / 'monitoring/grafana/provisioning/datasources/prometheus.yaml').read_text())
    assert config['datasources'][0]['uid'] == 'mlops_prometheus'
    prometheus = yaml.safe_load((ROOT / 'monitoring/prometheus.yaml').read_text())
    assert prometheus['global']['scrape_interval'] == '60s'
    assert prometheus['scrape_configs'][0]['static_configs'][0]['targets'] == ['collector:9108']
