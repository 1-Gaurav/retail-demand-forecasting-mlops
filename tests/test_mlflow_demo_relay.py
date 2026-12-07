"""Exercise the manifest's actual Python program against local TCP/TLS fixtures."""

from contextlib import contextmanager
import http.client
import os
from pathlib import Path
import signal
import socket
import socketserver
import ssl
import subprocess
import sys
import threading
import time
import uuid

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]
POD = yaml.safe_load((ROOT / 'k8s/mlflow-demo-relay.yaml').read_text())
CONTAINER = POD['spec']['containers'][0]
PROGRAM = CONTAINER['args'][0]


def unused_port():
    with socket.socket() as stream:
        stream.bind(('127.0.0.1', 0))
        return stream.getsockname()[1]


@contextmanager
def relay(target_port):
    port = unused_port()
    environment = {
        'RELAY_TARGET_IP': '127.0.0.1',
        'RELAY_TARGET_PORT': str(target_port),
        'RELAY_LISTEN_PORT': str(port),
    }
    image = os.environ.get('MLFLOW_RELAY_TEST_IMAGE')
    name = 'mlflow-relay-test-' + uuid.uuid4().hex[:12]
    if image:
        command = [
            'docker', 'run', '--rm', '--pull=never', '--name', name,
            '--network', 'host', '--user', '1000:1000', '--read-only',
            '--cap-drop', 'ALL', '--security-opt', 'no-new-privileges',
            '--memory', '64m', '--cpus', '0.1', '--pids-limit', '32',
        ]
        for key, value in environment.items():
            command.extend(['--env', key + '=' + value])
        command.extend(['--entrypoint', 'python', image, '-I', '-B', '-u', '-c', PROGRAM])
    else:
        command = [sys.executable, '-I', '-B', '-u', '-c', PROGRAM]
    process = subprocess.Popen(command, env={**os.environ, **environment},
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.monotonic() + 15
        while True:
            if process.poll() is not None:
                pytest.fail('Relay exited before becoming ready: ' + process.communicate()[1])
            try:
                with socket.create_connection(('127.0.0.1', port), timeout=0.2):
                    break
            except OSError:
                if time.monotonic() > deadline:
                    pytest.fail('Relay did not become ready')
                time.sleep(0.05)
        yield port, process, name
    finally:
        if image:
            subprocess.run(['docker', 'stop', '--time', '10', name],
                           check=False, capture_output=True, timeout=15)
        elif process.poll() is None:
            process.send_signal(signal.SIGTERM)
        output, errors = process.communicate(timeout=12)
        assert process.returncode == 0, errors
        assert 'Relay stopped' in output
        assert not errors


class EchoHandler(socketserver.BaseRequestHandler):
    def handle(self):
        data = bytearray()
        while chunk := self.request.recv(65536):
            data.extend(chunk)
        self.request.sendall(data)


@contextmanager
def server(handler):
    with socketserver.ThreadingTCPServer(('127.0.0.1', 0), handler) as instance:
        instance.daemon_threads = True
        thread = threading.Thread(target=instance.serve_forever)
        thread.start()
        try:
            yield instance
        finally:
            instance.shutdown()
            thread.join(timeout=3)


def test_manifest_has_only_one_restricted_pod():
    assert POD['kind'] == 'Pod'
    spec = POD['spec']
    assert not spec.get('hostNetwork') and not spec.get('volumes')
    assert spec['automountServiceAccountToken'] is False
    assert spec['securityContext']['runAsNonRoot'] is True
    assert spec['securityContext']['runAsUser'] == 1000
    assert spec['securityContext']['seccompProfile']['type'] == 'RuntimeDefault'
    assert CONTAINER['imagePullPolicy'] == 'Never'
    assert '@sha256:' in CONTAINER['image']
    assert CONTAINER['securityContext'] == {
        'allowPrivilegeEscalation': False, 'readOnlyRootFilesystem': True,
        'capabilities': {'drop': ['ALL']},
    }
    assert {item['name']: item['value'] for item in CONTAINER['env']} == {
        'RELAY_TARGET_IP': '10.20.0.4', 'RELAY_TARGET_PORT': '443',
        'RELAY_LISTEN_PORT': '8443',
    }
    assert CONTAINER['resources']['requests'] == {'cpu': '25m', 'memory': '32Mi'}
    assert CONTAINER['resources']['limits'] == {'cpu': '100m', 'memory': '64Mi'}
    assert '127.0.0.1' in PROGRAM
    assert 'ssl' not in PROGRAM
    compile(PROGRAM, '<relay>', 'exec')


def test_large_binary_transfer_half_close_and_concurrent_clients():
    with server(EchoHandler) as upstream, relay(upstream.server_address[1]) as (port, _, _):
        failures = []

        def exchange():
            try:
                payload = bytes(range(256)) * 4096
                with socket.create_connection(('127.0.0.1', port), timeout=10) as stream:
                    stream.sendall(payload)
                    stream.shutdown(socket.SHUT_WR)
                    received = bytearray()
                    while chunk := stream.recv(65536):
                        received.extend(chunk)
                assert received == payload
            except Exception as error:
                failures.append(error)

        threads = [threading.Thread(target=exchange) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=20)
            assert not thread.is_alive()
        assert not failures


def test_upstream_failure_does_not_stop_listener():
    with relay(unused_port()) as (port, process, _):
        with socket.create_connection(('127.0.0.1', port), timeout=3) as stream:
            stream.sendall(b'probe')
            assert stream.recv(1) == b''
        assert process.poll() is None


def test_termination_closes_idle_connections():
    with server(EchoHandler) as upstream:
        with relay(upstream.server_address[1]) as (port, _, _):
            stream = socket.create_connection(('127.0.0.1', port), timeout=3)
            stream.sendall(b'pending response')
        try:
            assert stream.recv(1) == b''
        except ConnectionResetError:
            pass  # Shutdown may discard bytes that the worker has not read yet.
        stream.close()


def test_tls_and_authentication_stay_end_to_end(tmp_path):
    certificate, key = tmp_path / 'server.crt', tmp_path / 'server.key'
    subprocess.run([
        'openssl', 'req', '-x509', '-newkey', 'rsa:2048', '-nodes', '-days', '1',
        '-subj', '/CN=tracking.mlflow.internal', '-addext',
        'subjectAltName=DNS:tracking.mlflow.internal', '-keyout', str(key),
        '-out', str(certificate),
    ], check=True, capture_output=True)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(certificate, key)
    received = []

    class TlsHandler(socketserver.BaseRequestHandler):
        def handle(self):
            try:
                with context.wrap_socket(self.request, server_side=True) as stream:
                    request = bytearray()
                    while b'\r\n\r\n' not in request:
                        chunk = stream.recv(4096)
                        if not chunk:
                            return
                        request.extend(chunk)
                    received.append(bytes(request))
                    # Synthetic fixture credentials only, never production material.
                    status = '200 OK' if b'Authorization: Basic ZGVtbzp0ZXN0' in request else '401 Unauthorized'
                    stream.sendall(('HTTP/1.1 ' + status + '\r\nContent-Length: 0\r\nConnection: close\r\n\r\n').encode())
            except ssl.SSLError:
                pass

    with server(TlsHandler) as upstream, relay(upstream.server_address[1]) as (port, _, _):
        trusted = ssl.create_default_context(cafile=str(certificate))

        def request(client_context, hostname, authentication=None):
            raw = socket.create_connection(('127.0.0.1', port), timeout=5)
            try:
                secured = client_context.wrap_socket(raw, server_hostname=hostname)
            except Exception:
                raw.close()
                raise
            connection = http.client.HTTPConnection(hostname)
            connection.sock = secured
            try:
                headers = {'Authorization': authentication} if authentication else {}
                connection.request('GET', '/health', headers=headers)
                return connection.getresponse().status
            finally:
                connection.close()

        assert request(trusted, 'tracking.mlflow.internal') == 401
        assert request(trusted, 'tracking.mlflow.internal', 'Basic aW52YWxpZA==') == 401
        assert request(trusted, 'tracking.mlflow.internal', 'Basic ZGVtbzp0ZXN0') == 200
        for hostname in ('wrong.internal', '127.0.0.1'):
            with pytest.raises(ssl.SSLCertVerificationError):
                request(trusted, hostname)
        with pytest.raises(ssl.SSLCertVerificationError):
            request(ssl.create_default_context(), 'tracking.mlflow.internal')
        assert len(received) == 3
        assert all(b'Host: tracking.mlflow.internal' in request for request in received)

        airflow_image = os.environ.get('MLFLOW_RELAY_AIRFLOW_TEST_IMAGE')
        if airflow_image:
            gateway = subprocess.check_output([
                'docker', 'network', 'inspect', 'bridge', '--format',
                '{{(index .IPAM.Config 0).Gateway}}',
            ], text=True).strip()
            subnet = subprocess.check_output([
                'docker', 'network', 'inspect', 'bridge', '--format',
                '{{(index .IPAM.Config 0).Subnet}}',
            ], text=True).strip()
            bridge_port = unused_port()
            bridge = subprocess.Popen([
                'socat', f'TCP4-LISTEN:{bridge_port},bind={gateway},range={subnet},reuseaddr,fork',
                f'TCP4:127.0.0.1:{port}',
            ], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            try:
                deadline = time.monotonic() + 3
                while True:
                    try:
                        with socket.create_connection((gateway, bridge_port), timeout=0.2):
                            break
                    except OSError:
                        assert bridge.poll() is None
                        if time.monotonic() > deadline:
                            pytest.fail('Local bridge fixture did not start')
                        time.sleep(0.05)
                with socket.create_connection((gateway, bridge_port), timeout=2,
                                              source_address=('127.0.0.1', 0)) as denied:
                    try:
                        assert denied.recv(1) == b''
                    except ConnectionResetError:
                        pass
                client_code = '''
import http.client, socket, ssl
host = 'tracking.mlflow.internal'
trusted = ssl.create_default_context(cafile='/tmp/relay-test-ca.crt')
for authentication, expected in [(None, 401), ('Basic aW52YWxpZA==', 401), ('Basic ZGVtbzp0ZXN0', 200)]:
    connection = http.client.HTTPSConnection(host, PORT, context=trusted, timeout=5)
    headers = {'Authorization': authentication} if authentication else {}
    connection.request('GET', '/health', headers=headers)
    assert connection.getresponse().status == expected
    connection.close()
for context, name in [(trusted, 'wrong.internal'), (ssl.create_default_context(), host)]:
    raw = socket.create_connection((host, PORT), timeout=5)
    try:
        context.wrap_socket(raw, server_hostname=name)
    except ssl.SSLCertVerificationError:
        raw.close()
    else:
        raise AssertionError('Invalid TLS identity was accepted')
try:
    direct = socket.create_connection((host, DIRECT_RELAY), timeout=1)
except OSError:
    pass
else:
    direct.close()
    raise AssertionError('Loopback relay was reachable on the bridge gateway')
print('Airflow Docker bridge: TLS, authentication, wrong hostname and untrusted CA passed')
'''.replace('PORT', str(bridge_port)).replace('DIRECT_RELAY', str(port))
                result = subprocess.run([
                    'docker', 'run', '--rm', '--pull=never', '--read-only',
                    '--network', 'bridge', '--cap-drop', 'ALL',
                    '--security-opt', 'no-new-privileges',
                    '--add-host', 'tracking.mlflow.internal:' + gateway,
                    '--mount', f'type=bind,src={certificate},dst=/tmp/relay-test-ca.crt,readonly',
                    '--entrypoint', '/opt/airflow/mlops-venv/bin/python',
                    airflow_image, '-I', '-B', '-c', client_code,
                ], capture_output=True, text=True, timeout=30)
                assert result.returncode == 0, result.stderr
                print(result.stdout.strip())
            finally:
                bridge.terminate()
                bridge.communicate(timeout=3)
