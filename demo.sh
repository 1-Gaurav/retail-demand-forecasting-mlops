#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*) windows=true ;;
  *)
    windows=false
    if grep -qi microsoft /proc/sys/kernel/osrelease; then
      windows=true
      export WSLENV="${WSLENV:+$WSLENV:}MLOPS_RAY_WORKERS/w:MLOPS_LAUNCHER_NO_BROWSER/w:MLOPS_LAUNCHER_PORT/w:MLOPS_AIRFLOW_PORT/w:MLOPS_RAY_PORT/w:MLOPS_MLFLOW_PORT/w:MLOPS_API_PORT/w:MLOPS_PROMETHEUS_PORT/w:MLOPS_GRAFANA_PORT/w"
    fi
    ;;
esac
if "$windows"; then
  for bundled in .launcher/node-v*-win-x64/node.exe .launcher/runtime/node-v*-win-x64/node.exe; do
    if [[ -x "$bundled" ]]; then exec "$bundled" launcher/cli.mjs "$@"; fi
  done
  if command -v node.exe >/dev/null; then exec node.exe launcher/cli.mjs "$@"; fi
fi
exec node launcher/cli.mjs "$@"
