"""Local CI checks and explicit Docker build inputs; never deploy or train."""

import argparse
import ast
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
TEST_FILES = [
    'test_main.py', 'test_data.py', 'test_preprocess.py',
    'test_azure_blob_storage.py', 'test_airflow_dag.py', 'test_airflow_runtime.py',
    'test_airflow_manifests.py', 'test_airflow_local_database.py',
    'test_airflow_verification_recovery.py', 'test_monitoring.py', 'test_ci.py',
]


def check_static():
    import yaml

    for directory in ['src', 'scripts', 'dags', 'tests']:
        for path in (ROOT / directory).glob('*.py'):
            ast.parse(path.read_bytes(), filename=str(path))
    yaml_paths = list(ROOT.glob('*.yaml')) + list(ROOT.glob('*.yml'))
    for directory in ['k8s', 'monitoring', '.github/workflows']:
        yaml_paths.extend((ROOT / directory).rglob('*.yaml'))
        yaml_paths.extend((ROOT / directory).rglob('*.yml'))
    for path in yaml_paths:
        list(yaml.safe_load_all(path.read_text(encoding="utf-8-sig")))
    for path in (ROOT / 'monitoring').rglob('*.json'):
        json.loads(path.read_text(encoding="utf-8-sig"))
    for path in (ROOT / 'scripts').glob('*.sh'):
        subprocess.run(['bash', '-n', str(path)], check=True)
    print('Python, YAML, JSON and shell syntax passed')


def check_compose():
    """Parse copies with dummy settings; never read local environment files."""
    import yaml

    with tempfile.TemporaryDirectory(prefix='mlops-compose-') as directory:
        temporary = Path(directory)
        (temporary / 'dummy.env').write_text('')
        environment = {
            'PATH': os.environ.get('PATH', ''), 'HOME': directory,
            'POSTGRES_DB': 'ci_database', 'POSTGRES_USER': 'ci_user',
            'POSTGRES_PASSWORD': 'ci_dummy_only',
            'GRAFANA_ADMIN_PASSWORD': 'ci_dummy_only',
        }
        for source in sorted(ROOT.glob('compose*.yaml')):
            config = yaml.safe_load(source.read_text())
            # YAML aliases are resolved before replacing every service env_file.
            for service in config['services'].values():
                if 'env_file' in service:
                    service['env_file'] = [str(temporary / 'dummy.env')]
            target = temporary / source.name
            target.write_text(yaml.safe_dump(config))
            subprocess.run([
                'docker', 'compose', '--env-file', str(temporary / 'dummy.env'),
                '-f', str(target), '--profile', '*', 'config', '--quiet',
            ], env=environment, cwd=directory, check=True, timeout=30)
    print('All Compose configurations passed with dummy settings; no services started')


def run_tests():
    # One existing preprocessing test reads the project raw CSV. Create it only
    # in a fresh hosted CI checkout; never replace the workstation dataset.
    raw_path = ROOT / 'data/sales_data.csv'
    if not raw_path.exists():
        if os.environ.get('GITHUB_ACTIONS') != 'true':
            raise ValueError('Use an isolated CI checkout to prepare missing synthetic data')
        from src.generate_data import generate_sales_data
        raw_path.parent.mkdir(exist_ok=True)
        generate_sales_data().to_csv(raw_path, index=False, mode='x')
    import pytest
    return pytest.main([*[str(ROOT / 'tests' / name) for name in TEST_FILES], '-q', '-p', 'no:cacheprovider'])


def prepare_build_context(destination):
    """Allowlist source files; replace canonical data with a build-only fixture."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    files = [
        'Dockerfile', 'Dockerfile.dockerignore', 'Dockerfile.local.api',
        'Dockerfile.airflow', 'Dockerfile.local.airflow',
        'Dockerfile.airflow.dockerignore', '.dockerignore', 'requirements.txt',
        'requirements.api.txt', 'requirements.airflow.txt', 'requirements.local.txt',
        'requirements.torch-cpu.txt', 'requirements.render.txt',
        'package.json', 'package-lock.json', 'launcher/build.mjs', 'launcher/index.html',
        'launcher/main.jsx', 'launcher/style.css', 'launcher/public/sigmoid-logo.png',
        'scripts/render_models.py',
        'dags/mlops_pipeline.py', 'k8s/train-ray-aks-job.yaml',
        'scripts/airflow_runtime.py', 'scripts/validate_local_run.py',
    ]
    files.extend(str(path.relative_to(ROOT)) for path in (ROOT / 'src').glob('*.py'))
    for name in files:
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    (destination / 'data').mkdir()
    with (destination / 'data/processed_sales.csv').open('x', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['date', 'sku_id', 'sales', 'price', 'promotion', 'day_of_week',
                         'month', 'day_of_month', 'lag_1', 'lag_7', 'lag_14',
                         'rolling_mean_7', 'rolling_mean_14', 'split'])
        writer.writerow(['2024-01-01', 'SKU_001', 10, 9.99, 0, 0, 1, 1, 9, 9, 9, 9, 9, 'train'])
    print('Prepared allowlisted build context with synthetic build-only CSV')


if __name__ == '__main__':
    sys.path.insert(0, str(ROOT))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=['static', 'tests', 'compose', 'build-context'])
    parser.add_argument('destination', nargs='?')
    args = parser.parse_args()
    if args.operation == 'static':
        check_static()
    elif args.operation == 'compose':
        check_compose()
    elif args.operation == 'tests':
        raise SystemExit(run_tests())
    elif args.destination:
        prepare_build_context(args.destination)
    else:
        parser.error('build-context requires a new destination directory')
