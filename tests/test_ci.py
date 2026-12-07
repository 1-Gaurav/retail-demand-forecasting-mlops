"""CI safety checks; no GitHub, Docker daemon, Azure, or training calls."""

from pathlib import Path
import re

import pytest
import yaml

from scripts import ci_checks


ROOT = Path(__file__).resolve().parents[1]


def workflow(name):
    # BaseLoader preserves the GitHub YAML key "on" rather than treating it as True.
    return yaml.load((ROOT / '.github/workflows' / name).read_text(), Loader=yaml.BaseLoader)


def test_ci_has_no_credentials_or_privileged_pull_request_trigger():
    config = workflow('ci.yml')
    assert set(config['on']) == {'push', 'pull_request', 'workflow_dispatch', 'workflow_call'}
    assert config['permissions'] == {'contents': 'read'}
    assert config['jobs']['docker-build']['needs'] == 'checks'
    assert config['jobs']['docker-build']['strategy']['matrix']['dockerfile'] == [
        'Dockerfile', 'Dockerfile.local.api', 'Dockerfile.airflow', 'Dockerfile.local.airflow',
    ]
    text = (ROOT / '.github/workflows/ci.yml').read_text()
    assert 'secrets.' not in text and 'id-token:' not in text
    assert 'docker push' not in text and 'azure/login@' not in text


def test_release_is_manual_review_only_and_approval_gated():
    config = workflow('release.yml')
    assert set(config['on']) == {'workflow_dispatch'}
    assert config['permissions'] == {'contents': 'read'}
    review = config['jobs']['review']
    assert "vars.ENABLE_DEPLOYMENT_REVIEW == 'true'" in review['if']
    assert 'github.event.repository.default_branch' in review['if']
    assert review['environment'] == 'azure-release'
    assert review['timeout-minutes'] == '5'
    text = (ROOT / '.github/workflows/release.yml').read_text()
    assert not any(command in text for command in [
        'kubectl ', 'terraform ', 'airflow dags', 'az ', 'azure/login@',
        'docker push', 'id-token:', 'secrets.',
    ])


@pytest.mark.parametrize('filename', ['ci.yml', 'release.yml'])
def test_actions_are_sha_pinned_and_checkout_cannot_persist_credentials(filename):
    for job in workflow(filename)['jobs'].values():
        for step in job.get('steps', []):
            if 'uses' not in step:
                continue
            assert re.fullmatch(r'[A-Za-z0-9_/-]+@[a-f0-9]{40}', step['uses'])
            if step['uses'].startswith('actions/checkout@'):
                assert step['with']['persist-credentials'] == 'false'


def test_build_context_excludes_credentials_and_uses_a_new_synthetic_csv(monkeypatch, tmp_path):
    source = tmp_path / 'source'
    source.mkdir()
    files = ['Dockerfile', 'Dockerfile.dockerignore', 'Dockerfile.local.api',
             'Dockerfile.airflow', 'Dockerfile.local.airflow',
             'Dockerfile.airflow.dockerignore', '.dockerignore', 'requirements.txt',
             'requirements.api.txt', 'requirements.airflow.txt', 'requirements.local.txt',
             'requirements.torch-cpu.txt', 'requirements.render.txt',
             'package.json', 'package-lock.json', 'launcher/build.mjs', 'launcher/index.html',
             'launcher/main.jsx', 'launcher/style.css', 'launcher/public/sigmoid-logo.png',
             'scripts/render_models.py',
             'dags/mlops_pipeline.py', 'k8s/train-ray-aks-job.yaml', 'scripts/airflow_runtime.py',
             'scripts/validate_local_run.py', 'src/main.py']
    for name in files:
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('reviewed source')
    for name in ['.env.airflow.local', '.monitoring/password', '.kube/config', 'data/processed_sales.csv']:
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('must never enter the build')
    monkeypatch.setattr(ci_checks, 'ROOT', source)
    context = tmp_path / 'context'
    ci_checks.prepare_build_context(context)
    assert all(not (context / name).exists() for name in ['.env.airflow.local', '.monitoring', '.kube'])
    assert 'must never enter the build' not in (context / 'data/processed_sales.csv').read_text()
    assert len((context / 'data/processed_sales.csv').read_text().splitlines()) == 2
    assert (source / 'data/processed_sales.csv').read_text() == 'must never enter the build'
    with pytest.raises(FileExistsError):
        ci_checks.prepare_build_context(context)


def test_local_test_runner_will_not_generate_or_overwrite_workstation_data(monkeypatch, tmp_path):
    monkeypatch.setattr(ci_checks, 'ROOT', tmp_path)
    monkeypatch.delenv('GITHUB_ACTIONS', raising=False)
    with pytest.raises(ValueError, match='isolated CI checkout'):
        ci_checks.run_tests()
    assert not (tmp_path / 'data').exists()


def test_ci_selection_excludes_training_and_live_integration_suites():
    assert all(name not in ci_checks.TEST_FILES for name in [
        'test_parallel.py', 'test_train_model.py', 'test_mlflow_tracking.py',
        'test_ray_client_startup.py', 'test_mlflow_proxy.py',
    ])
    assert 'test_airflow_dag.py' in ci_checks.TEST_FILES
    assert 'test_ci.py' in ci_checks.TEST_FILES


def test_compose_validation_uses_dummy_files_and_isolated_environment(monkeypatch, tmp_path):
    source = tmp_path / 'source'
    source.mkdir()
    (source / 'compose.yaml').write_text(
        'services:\n  app:\n    image: example:latest\n'
        '    env_file: [.env.private]\n'
    )
    monkeypatch.setattr(ci_checks, 'ROOT', source)
    monkeypatch.setenv('POSTGRES_PASSWORD', 'private-workstation-value')
    calls = []

    def validate(command, **options):
        copied = Path(command[command.index('-f') + 1])
        config = yaml.safe_load(copied.read_text())
        dummy = Path(config['services']['app']['env_file'][0])
        assert dummy.read_text() == ''
        assert options['env']['POSTGRES_PASSWORD'] == 'ci_dummy_only'
        assert 'private-workstation-value' not in str(options)
        assert command[-2:] == ['config', '--quiet']
        assert options['timeout'] == 30
        calls.append(command)

    monkeypatch.setattr(ci_checks.subprocess, 'run', validate)
    ci_checks.check_compose()
    assert len(calls) == 1
    assert not (source / '.env.private').exists()
