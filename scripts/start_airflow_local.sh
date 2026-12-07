#!/bin/sh
set -eu

case "${1:-}" in
    api-server|scheduler|dag-processor) ;;
    *)
        echo "Choose api-server, scheduler, or dag-processor" >&2
        exit 1
        ;;
esac

if ! python -B -m scripts.airflow_runtime wait-for-migrations >/dev/null 2>&1; then
    echo "Airflow migration readiness check failed; service was not started" >&2
    exit 1
fi

case "${1:-}" in
    scheduler)
        MLFLOW_TRACKING_USERNAME=$(cat /run/mlflow-auth/username)
        MLFLOW_TRACKING_PASSWORD=$(cat /run/mlflow-auth/password)
        export MLFLOW_TRACKING_USERNAME MLFLOW_TRACKING_PASSWORD
        export NO_PROXY="${NO_PROXY:+$NO_PROXY,}tracking.mlflow.internal,airflow-api,airflow-postgres"
        export no_proxy="${no_proxy:+$no_proxy,}tracking.mlflow.internal,airflow-api,airflow-postgres"
        exec /usr/local/bin/with_azure_cli_login python -B -m scripts.airflow_runtime scheduler
        ;;
    api-server|dag-processor)
        exec python -B -m scripts.airflow_runtime "$1"
        ;;
esac
