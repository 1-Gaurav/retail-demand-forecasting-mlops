"""Run the six-stage local-first SKU forecasting pipeline."""

from datetime import timedelta
import hashlib
import os
from pathlib import Path
import subprocess
import sys

from airflow.sdk import dag, get_current_context, task


PROJECT_ROOT = Path(os.environ.get("MLOPS_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def pipeline_run_id():
    """Derive an isolated stable run ID so task retries reuse their artifacts."""
    context = get_current_context()
    identity = context["dag"].dag_id + ":" + context["run_id"]
    return "airflow_" + hashlib.sha256(identity.encode()).hexdigest()[:32]


@dag(
    dag_id="sku_forecasting_pipeline",
    schedule=None,
    catchup=False,
    max_active_runs=1,
    is_paused_upon_creation=True,
    default_args={"retries": 0},
    tags=["local", "ray", "mlflow"],
)
def sku_forecasting_pipeline():
    """Generate, validate, prepare, train, evaluate/register, and report exactly 100 SKUs."""

    def execute(stage, run_id=None):
        run_id = run_id or pipeline_run_id()
        python = os.environ.get("MLOPS_PYTHON_EXECUTABLE", sys.executable)
        context = get_current_context()
        config = context["dag_run"].conf or {}
        model_args = ["--all-models"] if config.get("all_models") is True else []
        subprocess.run(
            [python, "-m", "src.local_pipeline", stage, "--run-id", run_id,
             "--airflow-run-id", context["run_id"], *model_args],
            cwd=PROJECT_ROOT,
            env={**os.environ, "MLOPS_RUN_ID": run_id},
            check=True,
        )
        return run_id

    @task
    def generate_data():
        return execute("generate_data", pipeline_run_id())

    @task
    def validate_data(artifact_run_id):
        return execute("validate_data", artifact_run_id)

    @task
    def preprocess_data(artifact_run_id):
        return execute("preprocess_data", artifact_run_id)

    @task(execution_timeout=timedelta(hours=2))
    def ray_parallel_training(artifact_run_id):
        return execute("ray_parallel_training", artifact_run_id)

    @task(execution_timeout=timedelta(hours=2))
    def mlflow_tracking(artifact_run_id):
        return execute("mlflow_tracking", artifact_run_id)

    @task
    def evaluate_and_save_results(artifact_run_id):
        return execute("evaluate_and_save_results", artifact_run_id)

    run_id = generate_data()
    valid_run = validate_data(run_id)
    prepared_run = preprocess_data(valid_run)
    trained_run = ray_parallel_training(prepared_run)
    evaluated_run = mlflow_tracking(trained_run)
    evaluate_and_save_results(evaluated_run)


sku_forecasting_pipeline()
