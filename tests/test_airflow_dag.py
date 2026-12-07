"""Contract tests for the local six-stage Airflow pipeline."""

from pathlib import Path

from airflow.models import DagBag

ROOT = Path(__file__).resolve().parents[1]
DAG_PATH = ROOT / "dags" / "mlops_pipeline.py"
EXPECTED_TASKS = [
    "generate_data", "validate_data", "preprocess_data", "ray_parallel_training",
    "mlflow_tracking", "evaluate_and_save_results",
]


def test_local_dag_has_exactly_six_serial_tasks():
    bag = DagBag(dag_folder=str(DAG_PATH), include_examples=False)
    assert bag.import_errors == {}
    dag = bag.dags["sku_forecasting_pipeline"]
    assert len(dag.task_ids) == 6
    assert set(dag.task_ids) == set(EXPECTED_TASKS)
    for previous, following in zip(EXPECTED_TASKS, EXPECTED_TASKS[1:]):
        assert dag.get_task(previous).downstream_task_ids == {following}
    assert dag.schedule is None
    assert dag.catchup is False
    assert dag.max_active_runs == 1


def test_dag_import_does_not_execute_pipeline_stages():
    bag = DagBag(dag_folder=str(DAG_PATH), include_examples=False)
    assert bag.import_errors == {}
    assert set(bag.dags["sku_forecasting_pipeline"].task_ids) == set(EXPECTED_TASKS)
