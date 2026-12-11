# Retail Demand Forecasting MLOps

Train one XGBoost model for each of 100 retail SKUs. Use the
forecast and holdout error reports to evaluate inventory planning inputs.
The portfolio uses generated retail demand and a chronological holdout to
demonstrate the training and serving workflow.

## Live Demo

The Render Blueprint serves the current MLOps Control Center and standalone
FastAPI from one HTTPS origin. The public build displays historical evaluation
and links to Swagger for live predictions. The Control Center has a historical
chart and no prediction form. Its local infrastructure controls and logs are
available on the workstation. The public URL is assigned during deployment.

## Local startup

Run `npm start` from the project root. The launcher opens the existing Control
Center at `http://localhost:4173/` and waits for local service readiness. Select
**Run Pipeline** to train after two Ray workers are ready. Previously published
forecasts remain available while training runs.

## Architecture

```mermaid
flowchart LR
    subgraph Local["Local Docker Compose"]
        Airflow --> Ray["Ray head and workers"]
        Ray --> Results["Held-out predictions and evaluation CSVs"]
        Ray --> MLflow["MLflow tracking and model registry"]
        Prometheus --> Grafana
        Ray --> Prometheus
        LocalAPI["Local FastAPI"] --> Prometheus
        Control["Local React Control Center"] --> Results
    end
    Ray --> Bundle["Checksum-pinned native XGBoost bundle"]
    Bundle --> Render["Render Control Center and FastAPI"]
    Results --> Snapshot["Sanitized historical results snapshot"]
    Snapshot --> Render
    Caller["Browser and API clients"] --> Render
```

The Render service reads a release bundle containing 100 trained XGBoost models.
It runs one API process with an on-demand model cache. The existing benchmark
comparison is historical. The active MLflow workflow tracks 100 XGBoost runs and registers the champion.

| Path | Role |
|---|---|
| `src/`, `dags/` | Training, inference, data preparation, and Airflow orchestration |
| `launcher/` | Local React application and Compose launcher |
| `monitoring/` | Prometheus scrape configuration and Grafana provisioning |
| `k8s/`, `terraform/` | Existing Kubernetes and Azure infrastructure definitions |
| `scripts/`, `tests/` | Runtime tools, validation and tests |
| `results/` | Ignored local reports and deployment bundle |

## Model Performance

The previous three-family demonstration run `airflow_f9b4c9a300c84258b5a10cdf7ceb7315`
recorded 300 successful fits, 100 per family, on two Ray workers. It used the
project's generated retail dataset, with 109 chronological test days per SKU.
The six tasks recorded success: `generate_data`, `validate_data`,
`preprocess_data`, `ray_parallel_training`, `mlflow_tracking`, and
`evaluate_and_save_results`.

| Family | Test MAE | Test RMSE | Test MAPE | Test WAPE |
|---|---:|---:|---:|---:|
| Prophet | 6.74 | 9.21 | 10.48% | 10.10% |
| XGBoost | 7.37 | 10.23 | 11.02% | 11.06% |
| LSTM | 11.30 | 15.42 | 17.28% | 16.95% |

The run directory contains `model_comparison.csv`, `ray_training_results.csv`,
`airflow_task_status.csv`, and `mlflow_runs.csv`. Use
`python -m scripts.portfolio_reports --run <run-dir> --junit <junit-file> [...]`
to produce the held-out prediction detail and the test outcome CSV under
`results/`.

The [published evaluation summary](docs/model-evaluation.csv) contains
aggregate metrics only. The naive baseline scored **21.73% test WAPE**.
Prophet is the historical MLflow champion. The public API serves the compact
XGBoost bundle, with one trained model per SKU.

### Airflow, Ray, and model tracking

The local Airflow DAG runs six stages in order.

```mermaid
flowchart LR
    A[Generate data] --> B[Validate data] --> C[Preprocess data]
    C --> D[Train in Ray] --> E[Track in MLflow] --> F[Evaluate and publish]
    D --> H[Ray head]
    H --> W1[Worker 1]
    H --> W2[Worker 2]
```

Ray ran independent SKU/model fits on two workers. MLflow recorded model runs
and exposed a ready champion alias. Prometheus scraped the local runtime and
Grafana displayed service, worker, and pipeline metrics. The verified local
check returned data for all 16 Grafana queries.

## API Documentation

The standalone service exposes `GET /health`, `GET /docs`, and
`POST /predict`. The prediction request accepts `SKU_001` through
`SKU_100`, a positive price, a binary promotion flag, and an optional ISO
forecast date. Supply the 14 preceding daily demand observations, oldest first.

```bash
curl -fsS "$API_URL/predict" -H 'Content-Type: application/json' \
  -d '{"sku_id":"SKU_001","price":20,"promotion":0,"forecast_date":"2026-12-07","history":[50,51,52,49,48,50,52,50,51,52,49,48,50,52]}'
```

To run this API locally, install `requirements.render.txt` in a separate Python
3.13 environment, export the model bundle with the training environment, and
run `python -m uvicorn src.render_api:app --port 8010` from the directory
containing `render.yaml`.

## Render Deployment

1. The existing Render Free service uses branch `main`, the repository root
   as its Docker context, and `./Dockerfile`. Leave Docker Command empty so the
   image starts `src.render_api:app` on Render's assigned `PORT`. The Blueprint
   describes the same service and uses `/ready` as the readiness check.
2. The Dockerfile builds the existing React frontend and downloads the pinned
   public GitHub Release assets. It verifies both SHA-256 checksums and copies
   the frontend into the final Python image. The service runs independently
   of local Docker, Airflow, and MLflow.
3. For a new model release, export and review both assets using
   `python -m scripts.render_models export <verified-run-directory>` and
   `node launcher/export-public-results.mjs <verified-run-id>`. Publish the
   assets and update the paired release URL and checksum build arguments.
4. Set the GitHub Actions repository variable `RENDER_API_URL` to the assigned
   HTTPS origin. The app and API share that origin, so browser requests require
   no cross-origin permissions. `FORECAST_FRONTEND_ORIGIN` is optional for
   separately hosted clients.
5. Check `/health`, open `/docs`, and submit the example request. Record the
   first request after idle and a repeat request to measure cold and warm latency.
   Render documents 512 MB of memory for the free instance and idle spin-down.
   [Render free services](https://render.com/docs/free)

A checksum mismatch fails the build. The frontend stays up if inference artifacts become unavailable.
Re-export from the evaluated run and verify the release download and configured
checksum before retrying. Keep local dashboards and private credentials on the
workstation.

## CI/CD Pipeline

GitHub Actions runs the existing Python checks and Docker builds plus launcher
build and tests, standalone API tests, dependency auditing, and Git history
secret scanning. Render is configured to auto-deploy after checks pass. The
separate smoke workflow waits for the checked commit and verifies an actual
forecast from the live service when `RENDER_API_URL` is configured.

## Project Screenshots

**Production-mode preview captured locally.** The existing UI displays the
verified historical evaluation and the isolated inference API's health.

![Control Center production-mode preview with historical KPIs and FastAPI health](docs/screenshots/control-center-public-preview.png)

**Local infrastructure view from an earlier run.** The six service cards
reflect the workstation status at the time of capture.

![Local Control Center with Airflow, Ray, MLflow, Prometheus, Grafana and FastAPI cards](docs/screenshots/control-center-local.png)

## Test Results and Limitations

| Check | Verified result |
|---|---|
| Launcher | Four tests passed. Both builds produced identical CSS and logo assets. |
| Standalone API | Two tests passed, including HTTP prediction parity for all 100 trained XGBoost artifacts. |
| Free-tier simulation | An isolated Linux service capped at 512 MB and 0.1 CPU served all 100 SKU requests. The API process peaked at approximately 98 MiB. |
| Broader Windows test suite | 184 passed, 14 failed, 6 skipped, and 19 setup errors after excluding four modules with collection errors. |

Collection blockers included a missing Airflow package, Windows' lack of
`fcntl`, and Windows application control blocking Ray's native library.
The remaining Windows failures included TLS and proxy prerequisites,
POSIX permissions and symlink assumptions, and an unavailable preprocessing
fixture. The broader suite still needs a clean Linux run.

The Control Center shows saved evaluation charts. The existing prediction
button in its public build opens Swagger for new forecasts. Local
infrastructure controls, logs and administrative endpoints stay on the
workstation. Render's idle spin-down can delay the first request.

## Local Installation

### Start the local infrastructure

Run these commands from the outer project folder. The nested project folder also supports the Bash commands.

| Command | What it does |
|---|---|
| `bash demo.sh` | Starts or reuses the six Compose services, opens the local Control Center, and checks readiness. |
| `bash demo.sh --status` | Checks the live service endpoints and prediction frontend. Exits with an error if any are unavailable. |
| `bash demo.sh --retrain` | Starts or checks the infrastructure, then requests a fresh Airflow pipeline in the background. |
| `bash demo.sh --stop` | Stops the Compose containers and retains their volumes. Refuses to interrupt an active pipeline. |
| `.\start.bat` | Starts the stack from Windows PowerShell or File Explorer using native Windows Node.js. |
| `.\start.ps1 --status` | Checks readiness in Windows environments that permit PowerShell scripts. |

On Windows, use `start.bat` from either the outer workspace folder or this
repository. It resolves the project path from its own location. The launcher
waits for the Docker Linux engine and existing service endpoints, then opens
the Control Center. Docker Desktop can continue to use its internal WSL
backend. Starting an Ubuntu shell is unnecessary for this entry point.
The batch launcher works when Windows blocks unsigned PowerShell scripts.

The local Control Center opens at `http://localhost:4173/`. Use its existing dashboard links to reach Airflow, MLflow, Ray, Grafana, Prometheus, and FastAPI. Click **Run New Pipeline** or use `bash demo.sh --retrain` to request training. Airflow runs training in the background, and the frontend shows new forecast reports after verification. Normal startup leaves the Airflow run count unchanged. Set `MLOPS_RAY_WORKERS=2` for the verified four-CPU Docker host configuration.

Use Docker Compose v2 with a Linux Docker engine and Node.js 22.12 or later. The Windows launcher can reuse Node.js already present under `.launcher`. Explicit retraining uses host Python 3 and the existing Airflow and Grafana credentials. The Grafana password is in the ignored `.env.local` file. Airflow's local administrator credentials are in its persisted metadata volume.

Service port overrides use the corresponding `MLOPS_*_PORT` setting in `.env.local`. Set `MLOPS_LAUNCHER_NO_BROWSER=1` for terminal-only startup.

### Local Ray workers

Set `MLOPS_RAY_WORKERS=3` in the nested project's ignored `.env.local` to request three worker nodes. This is the default. The launcher reads the Docker engine's CPU and RAM limits and caps the count to leave resources for the Ray head, the other services, and the Docker VM. The plan reserves two CPUs and 2,500 MiB before assigning one CPU and 640 MiB per worker. Three workers require at least five Docker CPUs and 4,420 MiB of Docker RAM. Training requires two worker nodes.

When workers are present, the Ray head hosts the dashboard and job driver. Workers each run one fit at a time. The launcher's Ray health check verifies registration, and Prometheus discovers worker endpoints through Compose DNS. Startup applies topology changes only when there is no active Airflow run.

## Project objective

The local demo uses Ray to train an XGBoost, Prophet, and LSTM model for each of 100 SKUs. MLflow records 300 SKU fits and three family evaluations. The family with the lowest validation WAPE is registered as the champion, and FastAPI serves forecasts from that family's SKU artifacts.

Development will be local-first. Azure deployment is a later, explicitly approved step; this project setup does not provision cloud resources.

## Business use case

The demo generates exactly 720 daily observations for each of 100 SKUs. It splits the 72,000 rows chronologically into 50,400 training, 10,800 validation, and 10,800 test rows. The models use price, promotions, calendar fields, prior sales, and trailing sales averages to predict demand one day ahead.

Open `results/result.txt` after the launcher verifies the run. It records the six Airflow task states, held-out errors, Ray worker overlap, MLflow champion, service health, and output locations. The latest verified CSVs are under `data/` and `results/`, and run-specific copies and model artifacts retain the run ID.

## Technology stack

- **Language and data:** Python, Pandas, NumPy
- **Forecasting and evaluation:** XGBoost, Prophet, PyTorch LSTM, scikit-learn; MAE, MSE, RMSE, MAPE, WAPE, R², and forecast bias
- **Distributed training:** Ray and KubeRay
- **Experiment tracking and registry:** MLflow
- **Orchestration:** Apache Airflow
- **Serving:** FastAPI
- **Containers and platform:** Docker, Kubernetes, Azure Kubernetes Service (AKS)
- **Azure services:** Azure Blob Storage, Azure Container Registry (ACR), Azure Database for PostgreSQL
- **Infrastructure and delivery:** Helm, Terraform, GitHub Actions
- **Monitoring:** Prometheus and Grafana

## High-level pipeline architecture

```text
Synthetic retail sales data
          |
          v
Ingest and preprocess data; create leakage-safe time features
          |
          v
Chronological train / validation / test splits
          |
          v
Train one XGBoost model per SKU
     /                         \
Sequential training       Ray parallel training
     \                         /
      Compare runtime and forecast metrics
                     |
                     v
       MLflow experiments and model registry
                     |
          Airflow coordinates pipeline steps
                     |
       FastAPI serves registered forecasts
                     |
 Prometheus and Grafana monitor the service
```

During local development, data and artifacts will use local storage where practical. Later deployment can use Azure Blob Storage and PostgreSQL-backed MLflow tracking. Docker images can be built in ACR and deployed to AKS with Helm; Terraform and GitHub Actions will support repeatable infrastructure and delivery. Ray on Kubernetes will be introduced only when the local pipeline is understood and working.

## Main project requirements

- Generate or ingest exactly 100 SKUs × 720 daily observations by default (configurable with `MLOPS_HISTORICAL_DAYS`), with date, SKU ID, quantity, price, and promotion fields.
- Engineer time-series features without leaking validation or test information into training.
- Split observations chronologically into train, validation, and test sets.
- Train independent XGBoost, Prophet, and LSTM forecasting models for every SKU in parallel with Ray.
- Compare all model families on shared held-out dates using MAE, MSE, RMSE, MAPE, WAPE, R², and forecast bias.
- Log runs and register models with MLflow.
- Orchestrate pipeline steps with Airflow and serve forecasts with FastAPI.
- Containerize the application and provide a path to AKS deployment, Azure storage, Helm, Terraform, and GitHub Actions.
- Monitor the deployed service with Prometheus and Grafana.
- Keep local development useful and avoid unnecessary Azure spending.

## Development roadmap

1. **Phase 0 — Project initialization:** document the objective, architecture, requirements, and working rules.
2. **Phase 1 — Python project setup:** create a minimal runnable Python application and basic tests.
3. **Phase 2 — Dataset generation and ingestion:** generate reproducible synthetic SKU sales and validate the CSV locally.
4. **Phase 3 — Preprocessing and feature engineering:** create per-SKU lag and rolling features and chronological train, validation, and test splits.
5. **Phase 4 — Sequential model training:** train and evaluate independent per-SKU XGBoost models locally, one SKU at a time.
6. **Phase 5 — Parallel training and benchmarking:** compare Ray parallel training with sequential training.
7. **Phase 6 — Experiment tracking:** log sequential and parallel runs and model artifacts with MLflow.
8. **Phase 7 — Orchestration:** coordinate the existing local pipeline steps with Airflow.
9. **Phase 8 — Docker containerization:** package the existing local application and training scripts in a reproducible image.
10. **Phase 9 — Local Kubernetes execution:** run the Dockerized application as a Job in Minikube.
11. **Phase 10 — Local Ray cluster:** deploy one Ray head and one fixed Ray worker on Minikube with KubeRay.

Work on one phase at a time. Do not begin a later phase until requested.

## Local Python setup (Phase 1)

From the project root, create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell, activate it with:

```powershell
.venv\Scripts\Activate.ps1
```

Install the current project dependency (pytest):

```bash
python -m pip install -r requirements.txt
```

Run the application:

```bash
python src/main.py
```

Run the tests:

```bash
python -m pytest
```

## Phase 2: Generate and validate sales data

Synthetic data is computer-generated example data; it resembles retail sales but does not describe real customers or transactions. A SKU (stock keeping unit) is an identifier for one product. The current local pipeline generates daily sales for 100 SKUs over a configurable historical period (720 days by default). Weekly buying patterns, a small trend, random variation, promotions, and prices all affect the sales quantity. A fixed random seed makes values repeatable for the same date range.

Generate the CSV file:

```bash
python src/generate_data.py
```

The default script writes 72,000 records to `data/sales_data.csv`; set `MLOPS_HISTORICAL_DAYS` to change the days per SKU. Load and validate that file:

```bash
python src/ingest_data.py
```

The loader reads the CSV with Pandas and converts `date` values to datetimes. The validator checks the required columns, values, SKU counts, duplicate dates, and complete shared date range.

Run all tests, including the data checks:

```bash
python -m pytest
```

## Phase 3: Preprocessing and feature engineering

Preprocessing loads the raw CSV with the Phase 2 ingestion functions, validates it, sorts by SKU and date, and creates forecasting features. Calendar features describe the date: `day_of_week` is Monday through Sunday as 0–6, `month` is 1–12, and `day_of_month` is 1–31.

Lag features are earlier actual sales for the same SKU: `lag_1`, `lag_7`, and `lag_14` mean sales from 1, 7, and 14 days earlier. Rolling means average the previous 7 or 14 days for that SKU. The current day's sales are shifted out before averaging, so they are not part of their own features. This is a one-step-ahead setup where previous actual sales are available; it does not implement recursive multi-day forecasting.

After rows without the required history are removed, each SKU is split by date: the first 70% for training, the next 15% for validation, and the last 15% for testing. The script saves features and split labels to `data/processed_sales.csv` and leaves `data/sales_data.csv` unchanged.

Run preprocessing from the project root:

```bash
python src/preprocess_data.py
```

Run the complete test suite:

```bash
python -m pytest
```

## Phase 4: Sequential XGBoost training

XGBoost is a tree-based machine learning library that builds a sequence of small decision trees, with each new tree helping correct earlier prediction errors. We train one model per SKU because products can have different sales levels and patterns. Sequential training means the program completes one SKU's model before moving to the next, which keeps local resource use predictable.

The training script reads `data/processed_sales.csv` and uses the existing Phase 3 split labels. Each model is fit on its SKU's training rows; validation rows are supplied for evaluation during fitting, and the test rows are used only for the final evaluation. The test set is not used to fit or tune the model. Predictors are numeric price, promotion, calendar, lag, and rolling features; date, SKU ID, and target sales are excluded.

This is one-step-ahead evaluation with observed historical sales: lag features can use actual sales from earlier dates. It does not provide recursive multi-day forecasts when actual sales are unavailable.

Metrics describe prediction errors:

- **MAE:** average absolute error, in sales units.
- **RMSE:** square root of average squared error, in sales units; larger errors count more.
- **MAPE:** average percentage error over non-zero actual sales; zero actuals are excluded.
- **WAPE:** total absolute error divided by total actual sales, as a percentage.

If all actual sales are zero, MAPE and WAPE are undefined: Python returns `NaN`, CSV files contain empty metric cells, and MLflow records an `undefined` status tag instead of a numeric value. MAE and RMSE remain available. Generated model files go to `models/<run_id>/`, and per-SKU evaluation metrics go to `results/<run_id>/sequential_metrics.csv`. Both output directories are created when training runs and ignored by Git.

Run preprocessing first if the processed dataset is missing or needs refreshing, then train:

```bash
python src/preprocess_data.py
python src/train_model.py
```

Run all tests with:

```bash
python -m pytest
```

## Phase 5: Ray parallel training and benchmarking

Ray is a Python library for running work in parallel across CPU resources. Here, each SKU is an independent task, so Ray workers can train different SKU models at the same time. A function marked with `@ray.remote(num_cpus=1)` becomes a Ray task and reserves one CPU while it runs. Each XGBoost model also uses `n_jobs=1`, preventing nested parallelism. The default local Ray budget is two CPUs, and Ray schedules queued tasks within that limit.

Sequential training finishes one SKU before starting the next. Ray parallel training submits one task per SKU and collects each model and its metrics. Both approaches use Phase 3's same processed data and split labels, the same features and XGBoost settings, and the same evaluation functions. Ray changes execution strategy, not the XGBoost algorithm or expected accuracy. Model predictions are compared with a small numerical tolerance.

Run parallel training on three SKUs first:

```bash
python src/train_parallel.py --sku-limit 3 --cpu-budget 2
```

Run on the full dataset by omitting `--sku-limit`. Parallel models are saved to `models/parallel/<run_id>/`, and their metrics to `results/<run_id>/parallel_metrics.csv`; sequential outputs are kept separately.

Run a small sequential-versus-parallel benchmark:

```bash
python src/benchmark.py --skus 3 --cpu-budget 2
```

The benchmark runs each workload separately on the same SKUs without saving models. It measures Ray startup separately; the parallel task duration includes task scheduling and data transfer, but excludes Ray initialization. Speedup is calculated as sequential duration divided by parallel duration. A value above 1 means the measured parallel workload completed faster; small workloads may be slower because Ray has scheduling overhead. Results are written to `results/<run_id>/benchmark.csv`.

## Phase 6: MLflow experiment tracking

MLflow records model experiments so training runs can be inspected and compared later. An **experiment** groups related work; this project uses `sku-sales-forecasting`. A **run** is one training attempt for one SKU, named like `SKU_001_sequential` or `SKU_001_parallel`. **Parameters** describe model settings such as tree count and learning rate. **Metrics** describe validation and test errors and training duration. **Artifacts** are saved files associated with a run; this phase logs the existing `.joblib` model file. Optional XGBoost packaging and candidate registration are described in the local Model Registry section below.

The default tracking server is `http://127.0.0.1:5000`. Set `MLFLOW_TRACKING_URI` to use another server or a local SQLite database such as `sqlite:///mlflow.db`. Logging is optional and disabled by default, so existing training commands and outputs continue to work. When enabled, the sequential trainer logs runs after saving the existing model and metrics. The Ray trainer waits for worker results, then logs from the driver so Ray workers do not write concurrently to the local MLflow store.

Start the local MLflow UI and tracking server in one terminal:

```bash
mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts
```

In another terminal, enable logging for sequential or Ray training:

```bash
python src/train_model.py --mlflow
python src/train_parallel.py --sku-limit 3 --cpu-budget 2 --mlflow
```

Open `http://127.0.0.1:5000` in a browser and select the `sku-sales-forecasting` experiment to inspect runs, parameters, metrics, tags, and model artifacts.

## Azure Blob Storage integration

The training scripts continue to write models and metrics to their existing local folders. To also use Azure Blob Storage, install the Azure packages with `python -m pip install -r requirements.txt`, set `AZURE_STORAGE_ACCOUNT` to the storage account name, and authenticate with an identity supported by `DefaultAzureCredential` (for example, `az login` for local development). That identity needs permission to read and write blobs in the existing `datasets`, `models`, and `results` containers. No account keys, connection strings, or SAS tokens are used.

Upload the local raw dataset and, when it exists, the processed training dataset to the existing `datasets` container. The processed dataset is stored at `datasets/processed/processed_sales.csv`:

```bash
export AZURE_STORAGE_ACCOUNT="your-storage-account-name"
python -m src.azure_blob_storage
```

The training backend defaults to local storage. Set `MLOPS_STORAGE_BACKEND=azure` or pass `--storage-backend azure` to either training script to download `datasets/processed/processed_sales.csv` before training and upload the resulting model files and metrics. The training still keeps local copies. Sequential model blobs use `sequential/<run_id>/`; Ray models use `parallel/<run_id>/`. Metrics use `<run_id>/<filename>` in the `results` container. Training uploads refuse to overwrite existing blobs.

```bash
MLOPS_STORAGE_BACKEND=azure python src/train_model.py --max-skus 3
MLOPS_STORAGE_BACKEND=azure python src/train_parallel.py --sku-limit 3 --cpu-budget 2
```

For local use or tests, leave the backend set to `local`; Azure credentials are not needed. Storage helper tests replace the Azure clients with mocks. Azure access requires that the named containers already exist; this integration does not provision, modify, or delete Azure resources.

## Phase 7: Orchestrate the pipeline with Airflow

The existing `sku_forecasting_pipeline` DAG keeps five tasks:

| Task | Behavior |
| --- | --- |
| `generate_data` | Run the existing sales data generator. |
| `validate_data` | Run the existing CSV ingestion/validation script. |
| `preprocess_data` | Run the existing feature/split script, then publish both datasets with `upload_existing_datasets()`. |
| `train_models` | Create and monitor a Job from `k8s/train-ray-aks-job.yaml`, connecting to the existing AKS Ray cluster. |
| `verify_results` | Download this execution's Blob metrics, match all 100 successful cloud MLflow runs and four evaluation metrics, and read the existing Registry candidate status. |

The DAG uses the working training image and manifest without changing training
parameters, workload identity, Blob configuration, Secret references, or CA
mounts. Model registration remains opt-in and is **not** enabled by the DAG;
`sku_sales_SKU_001@candidate` is only read. Existing models and aliases are not
updated. The Registry check confirms readiness, not that the candidate came from
the new pipeline run. Promotion remains a separate action.

Each Airflow DAG run gets a deterministic `airflow_<hash>` pipeline ID and Job
name. Clearing/retrying `train_models` for that same run reattaches to its Job,
including a completed or failed Job. It never deletes or recreates it. A missing
Job during monitoring or a mismatched Job fails safely. A new DAG run means a
new 100-SKU training execution. Keep completed Jobs for this retry protection.
The manifest's one-hour deadline remains unchanged; monitoring defaults to
3,900 seconds. No schedule, catchup, or automatic task retries are enabled;
newly discovered DAGs start paused and only one DAG run is allowed at a time.

### Runtime configuration

Set these on the Airflow task runner, not only its web/API process. Values that
contain credentials must come from Kubernetes Secret references.

| Variable | Required value/source |
| --- | --- |
| `MLOPS_PROJECT_ROOT` | Absolute project root in the Airflow runtime, for example `/app`. Include `src/`, `dags/`, and the existing `k8s/train-ray-aks-job.yaml`. |
| `MLOPS_PYTHON_EXECUTABLE` | Python with the orchestration dependencies in `requirements.airflow.txt`. The image sets `/opt/airflow/mlops-venv/bin/python`; training dependencies remain in the existing Ray image. |
| `AIRFLOW__CORE__DAGS_FOLDER` | Project `dags/` directory; the old local config points at `.airflow/dags` instead. |
| `AIRFLOW__CORE__EXECUTOR` | `LocalExecutor`, retaining the current executor. |
| `AIRFLOW__CORE__LOAD_EXAMPLES` | `False`. |
| `AIRFLOW__CORE__DAGS_ARE_PAUSED_AT_CREATION` | `True`; also pause any previously discovered copy of the DAG before deployment. |
| `MLOPS_KUBERNETES_NAMESPACE` | `default`. |
| `MLOPS_KUBERNETES_CONTEXT` | `aks-azure-mlops` only for an external runner using kubeconfig; leave unset inside AKS to use its service account. |
| `AZURE_STORAGE_ACCOUNT` | Existing storage account from the training manifest. Airflow's identity needs dataset upload and results download access. |
| `MLFLOW_TRACKING_URI`, `MLFLOW_REGISTRY_URI` | `https://tracking.mlflow.internal` (both default to this endpoint). Loopback, a different Registry, and disabled TLS verification are rejected. |
| `MLFLOW_TRACKING_SERVER_CERT_PATH` | `/etc/mlflow-ca/ca.crt`, mounted read-only from existing `mlflow-private-ca`. |
| `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD` | Keys `username` and `password` from existing `mlflow-proxy-auth`. |
| `MLOPS_EXPECTED_SKU_COUNT` | Default `100`, matching the unchanged training manifest. |
| `MLOPS_REGISTRY_MODEL_NAME`, `MLOPS_REGISTRY_ALIAS` | Defaults `sku_sales_SKU_001` and `candidate`; read-only verification. |

### Minimum AKS deployment prerequisites

The locally prepared AKS manifest is `k8s/airflow-aks.yaml`; it has not been applied.
See the AKS manifest preparation section below for its prerequisites and capacity blocker.
The separate local runtime is now packaged in `Dockerfile.airflow`: Airflow
**3.1.2**, FAB authentication **3.0.1**, PostgreSQL drivers, **PyYAML 6.0.3**,
`kubectl` **v1.36.4**, the unchanged DAG, project source, and working Job manifest.
`requirements.airflow.txt` installs only the data preparation and verification
dependencies in a separate MLOps Python environment, preventing dependency
conflicts with Airflow. Confirm `kubectl` compatibility with the live API server
before deployment. Ray images are not rebuilt by this runtime preparation.

Keep the current LocalExecutor with one scheduler/task runner and a writable
project workspace (`data/`, `results/`). The first three tasks share local
files. Preserve that workspace across Pod replacement if runs must resume after
replacement; configure durable Airflow logs as well. Do not move these tasks to
separate Pods without addressing their existing shared-file dependency. Set
concurrency and resource requests to fit the available AKS capacity alongside
Ray; one active DAG does not remove Airflow scheduler/API memory requirements.

Airflow needs its own supported production metadata database and user,
configured using Secret references, plus the normal Airflow 3 API, scheduler,
and DAG processor configuration and authentication/signing secrets. Local
SQLite is not the AKS deployment configuration. Do not point Airflow at the
MLflow database or reuse its tables. A separate database/user on the existing
PostgreSQL service can be assessed in the deployment phase; no existing database
or Azure infrastructure changes were made here.

Use an Airflow task-runner service account with namespaced RBAC in `default`:
`create/get` on `batch/jobs`, `get/list` on `pods`, and `get` on `pods/log`.
The DAG does not need delete, patch, or Kubernetes Secret-read API permissions.
Job creation permits running Pods with the template's service account, so keep
this permission limited to the Airflow runner. Configure its workload identity
for the existing Blob permissions using an approved identity/federation; the
training Job continues to use `ray-storage-sa` unchanged. Mount the existing
CA ConfigMap and inject existing authentication Secret keys into Airflow too.
Confirm DNS/network access to Kubernetes, Blob Storage and the private MLflow
HTTPS endpoint. Do not alter Ray, the proxy, or networking for this phase.

### Deployment and validation plan

1. The local runtime image is prepared; next prepare and review the Airflow AKS
   deployment configuration. Review database isolation, service-account
   permissions, identity, resource capacity, and CA/Secret mounts. Keep registry
   push, cloud database creation/migration, and deployment for explicit approval.
2. Render/review the eventual Airflow manifests and run server-side dry-run before
   applying them. Keep the DAG paused; do not trigger it during deployment.
3. After a separately approved deployment, check Airflow health and DAG import
   errors. From its task runner, perform read-only RBAC, Blob download, HTTPS
   MLflow and `sku_sales_SKU_001@candidate` checks. Do not run `airflow dags test`
   or `airflow tasks test`: these execute task bodies and can upload data or train.
4. Review one explicit manual training trigger separately. It will regenerate
   and overwrite the canonical input datasets, create one new training Job,
   and add 100 MLflow runs. Do not run a separate manual trainer or rerun upstream
   data tasks while a Job is active. Inspect the generated Job, task logs,
   run-specific Blob CSV and 100 matching FINISHED MLflow runs. Verify the
   candidate alias is unchanged. Retain the Job for retry safety.

To roll back this orchestration change later, pause the DAG and restore the
previous Airflow image/DAG. Pausing or stopping Airflow does not cancel an
already submitted Job; inspect it separately. Do not delete training Jobs or
restart the shared Ray/MLflow/PostgreSQL services as part of rollback.

### Local validation without training

Use an isolated Airflow home so these checks do not change the running local
Airflow configuration or its metadata database. Airflow 3.1.2 requires an
initialized metadata database even for these local CLI commands; initialize
only the scratch SQLite database under `/tmp`:

```bash
AIRFLOW_HOME=/tmp/azure-mlops-airflow-check \
AIRFLOW__DATABASE__SQL_ALCHEMY_CONN=sqlite:////tmp/azure-mlops-airflow-check/airflow.db \
AIRFLOW__CORE__LOAD_EXAMPLES=False \
.venv-airflow/bin/airflow db migrate

AIRFLOW_HOME=/tmp/azure-mlops-airflow-check \
AIRFLOW__DATABASE__SQL_ALCHEMY_CONN=sqlite:////tmp/azure-mlops-airflow-check/airflow.db \
AIRFLOW__CORE__DAGS_FOLDER="$PWD/dags" \
AIRFLOW__CORE__LOAD_EXAMPLES=False \
.venv-airflow/bin/airflow dags list --local

AIRFLOW_HOME=/tmp/azure-mlops-airflow-check \
AIRFLOW__DATABASE__SQL_ALCHEMY_CONN=sqlite:////tmp/azure-mlops-airflow-check/airflow.db \
AIRFLOW__CORE__DAGS_FOLDER="$PWD/dags" \
AIRFLOW__CORE__LOAD_EXAMPLES=False \
.venv-airflow/bin/airflow dags list-import-errors --local
```

`tests/test_airflow_dag.py` mocks all external operations. With the current two
local Python 3.13 environments, run it using Airflow's interpreter while making
the existing project test dependencies available after Airflow's packages:

```bash
AIRFLOW_HOME=/tmp/azure-mlops-airflow-check \
AIRFLOW__CORE__LOAD_EXAMPLES=False PYTHONDONTWRITEBYTECODE=1 \
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv-airflow/bin/python -B - <<'PYTEST'
from pathlib import Path
import sys
sys.path.append(str(Path('.venv/lib/python3.13/site-packages').resolve()))
import pytest
raise SystemExit(pytest.main([
    'tests/test_airflow_dag.py', 'tests/test_airflow_runtime.py',
    'tests/test_data.py', 'tests/test_preprocess.py', 'tests/test_azure_blob_storage.py',
    '-q', '-p', 'no:cacheprovider',
]))
PYTEST
```

This path is specific to the installed local Python version. A packaged Airflow
test environment should provide its own test dependencies. No additional
Kubernetes provider or executor is required by the DAG.

### Local runtime continuation (2026-10-29)

Inspection found the five-task DAG, its mocked tests, `Dockerfile.airflow`,
`Dockerfile.airflow.dockerignore`, `requirements.airflow.txt`, and
`scripts/airflow_runtime.py` already present. The local image
`azure-mlops-airflow:3.1.2-aks-20261029` (`44342298e4c5`) was already built and
matched those runtime sources. There is no project commit history in the current
checkout, so earlier test results cannot be reconstructed from Git. The checks
below were run during this continuation.

The remaining work was runtime validation, helper tests, and documentation.
Testing the existing image against a disposable PostgreSQL database found a
missing `asyncpg` driver. `Dockerfile.airflow` now installs **asyncpg 0.30.0**,
matching the [Airflow 3.1.2 Python 3.12 constraints](https://raw.githubusercontent.com/apache/airflow/constraints-3.1.2/constraints-3.12.txt).
Airflow 3 uses both regular and asynchronous database connections. The secret
helper now generates an explicit async URL using `ssl=verify-full` and
`PGSSLROOTCERT`, alongside the regular URL's `sslmode` and `sslrootcert` options.
This keeps CA and hostname verification enabled with each driver's supported
options; see [Airflow's async connection setting](https://airflow.apache.org/docs/apache-airflow/3.1.2/configurations-ref.html#sql-alchemy-conn-async)
and the [asyncpg TLS options](https://magicstack.github.io/asyncpg/current/api/index.html#asyncpg.connect).

The helper keeps its existing operations:

- `prepare-secret`: read `AIRFLOW_DATABASE_HOST` and optional
  `AIRFLOW_DATABASE_PORT`; write a new mode-0600 environment file with random
  credentials and signing keys. Existing files are never overwritten.
- `prepare-database`: use approved `PGHOST`, `PGUSER`, and `PGPASSWORD` to create
  only a new `airflow` database and restricted `airflow` login. Refuse existing
  names. This operation is **not approved against Azure** by local preparation.
- `initialize`: migrate only Airflow metadata, create its FAB administrator if
  absent, preserve an existing password, and pause a discovered pipeline DAG.
- `wait-for-migrations`, `api-server`, `scheduler`, and `dag-processor`: start the
  corresponding Airflow command. They require the isolated PostgreSQL URL.

Mount the database CA at `/etc/airflow-db-ca/ca.crt`. All components must receive
the same database URLs, Fernet key, API JWT secret, and API session secret from
protected configuration. Set `AIRFLOW__CORE__EXECUTION_API_SERVER_URL` to the
eventual API service's `/execution/` endpoint. Give only the one-time bootstrap
process the administrator/database-administration credentials. No production
credentials were generated or cloud metadata initialized here.

The corrected image uses the separate local tag
`azure-mlops-airflow:3.1.2-local-validated-20261029`; the previous image is retained.
The validated image ID is `e8dc43009953` (Linux amd64, non-root `airflow` user).
This host lacks Docker Buildx, so the build used an explicit tar allowlist rather
than relying on legacy Docker to honor a Dockerfile-specific ignore file:

```bash
tar -cf - Dockerfile.airflow requirements.airflow.txt src/*.py \
  dags/mlops_pipeline.py k8s/train-ray-aks-job.yaml scripts/airflow_runtime.py |
  docker build --pull=false -f Dockerfile.airflow \
    -t azure-mlops-airflow:3.1.2-local-validated-20261029 -
```

The context contains no credentials, local environments, datasets, model files,
or Terraform state. `Dockerfile.airflow.dockerignore` remains available for
Docker builds that support per-Dockerfile ignore rules. The default image
command prints the Airflow version; it does not launch the pipeline.

`tests/test_airflow_runtime.py` adds checks for database/login isolation,
restricted role creation using a mocked database, protected secret permissions,
TLS configuration, refusing overwrites, hiding error details, migration commands,
and component startup arguments. The local test command above also checks the
unchanged DAG's five tasks, retry protection, read-only Registry verification,
dataset assumptions, chronological splits, feature leakage boundaries, and
mocked Blob operations. It excludes suites that fit models or start Ray.
Set `MLOPS_TEST_AIRFLOW_IMAGE=azure-mlops-airflow:3.1.2-local-validated-20261029`
when running that test command to include the opt-in Docker regression check.
It loads both PostgreSQL engines in the actual image with networking disabled;
this catches the missing optional driver even when `pip check` passes. Without
that variable, only this image check is skipped.

Validation completed on 2026-10-29:

- **85 tests passed**, including the opt-in image regression check. Both image
  Python environments also passed `pip check`; packaged data/Blob/MLflow imports
  and the Airflow/`kubectl` version checks passed.
- Image CLI checks discovered exactly the existing five tasks with no import
  errors. No task-testing or DAG-testing command was run.
- A separate PostgreSQL 16 container with no external network or published ports
  exercised role/database creation, migrations, FAB initialization, and repeated
  initialization without changing the existing admin password. Regular and async
  connections both used CA and hostname verification, TLS, and database password
  authentication. The runtime used pool size `2`, maximum overflow `1`, and
  parallelism `1`; review connection capacity when preparing AKS settings.
- The API, LocalExecutor scheduler, and DAG processor became healthy. Anonymous
  API access was rejected, authenticated DAG access succeeded, and metadata
  confirmed the DAG was paused with **zero DAG runs and zero import errors**.
  All temporary containers and their test metadata were removed afterward.
- Checksums confirmed the DAG, training manifest, Ray configuration, project
  source, and Terraform files were unchanged. No training, cloud deployment,
  registry push, or existing-service restart occurred.

Local Airflow runtime preparation is complete. Its following manifest preparation
is recorded below. Live database changes, ACR push, and applying manifests still
require explicit cloud approval. Local validation does not establish live
Airflow-to-Azure connectivity.

### Airflow AKS manifest preparation (2026-10-29)

`k8s/airflow-aks.yaml` adds seven resources in `default`: an Airflow service
account, namespaced Role and RoleBinding, runtime ConfigMap, one persistent
volume claim, private API Service, and one Deployment. No existing Airflow
manifests were found. Existing Ray/training manifests, the runtime image/helper,
five-task DAG, and Terraform remain unchanged. The user confirmed successful
100-SKU Ray training and Azure MLflow/Registry verification; those completed
workloads were not repeated during this phase.

The single Pod has separate API, scheduler, and DAG processor containers using
the validated Airflow image. This keeps LocalExecutor and its shared files on
one host. One replica and `Recreate` prevent overlapping schedulers during an
ordinary Deployment update; updates have downtime. Do not scale this Deployment
or force-delete its Pod while tasks run. A single 8-GiB `managed-csi` RWO claim
holds `data/`, `results/`, and logs in separate subdirectories. The init container
creates these directories and calls the existing helper's `initialize`, which
migrates Airflow metadata and pauses the pipeline. It never provisions a
PostgreSQL database or receives a PostgreSQL administrator password.

The claim survives Deployment deletion. A future claim application can provision
an Azure Standard SSD managed disk, which incurs storage charges while retained,
even if Airflow is stopped. Deleting a claim with the class's Delete reclaim
policy can destroy its data. Keep the claim for rollback; any later cleanup or
additional AKS node capacity needs explicit approval. No disk was provisioned.

The runtime stays non-root and drops Linux capabilities. Small YAML anchors reuse
identical environment, mount, and security lists within this one file. All three
containers share the Pod's service account and trust boundary; only the scheduler
receives the existing MLflow username/password. The new `airflow-sa` Role permits
only Job create/get, Pod get/list, and Pod-log get in `default`. It cannot read
Secrets through the Kubernetes API or delete workloads. Job creation is powerful:
only trusted Airflow code/operators should control this Pod. `ray-storage-sa`
and its current permissions are not changed.

The new service account references the existing Blob identity's public client ID,
read from `ray-storage-sa`. Reusing the client ID does **not** establish trust for
a new service account. An approved federated credential must authorize subject
`system:serviceaccount:default:airflow-sa`, the cluster's OIDC issuer, and audience
`api://AzureADTokenExchange`. Existing Ray federation must remain intact. The Pod
carries the required workload identity label; see the
[AKS workload identity documentation](https://learn.microsoft.com/en-us/azure/aks/workload-identity-overview).
No identity, federation, or Azure role assignment was created or changed.

`airflow-api` is ClusterIP-only on port 8080. Its `/execution/` endpoint is shared
by the runtime components. There is no public IP, Ingress, LoadBalancer, or new
networking configuration. After a separately approved deployment, an operator
can use a localhost-bound port-forward for the authenticated UI. API readiness
checks the JSON metadata-database status rather than accepting HTTP 200 alone.
The scheduler uses its independent health server; the DAG processor uses its own
job heartbeat. These follow the
[Airflow 3.1.2 health checks](https://airflow.apache.org/docs/apache-airflow/3.1.2/administration-and-deployment/logging-monitoring/check-health.html).

#### Metadata database and Secret contract

The manifest references protected configuration; it deliberately contains no
Secret objects with dummy passwords, encoded credentials, or production values.
Provision the following inputs through approved secret management before applying
this Deployment. The helper's generated environment file is ignored by Git and
must remain mode 0600. It is a dotenv file, **not a shell script**: do not `source`
it because connection URLs contain shell metacharacters.

| Input | Required content and access |
| --- | --- |
| PostgreSQL | A separate database `airflow`, owned by login `airflow`, on an approved private TLS endpoint. Never use the MLflow database/login. |
| Secret `airflow-runtime` | `AIRFLOW__DATABASE__SQL_ALCHEMY_CONN`, `AIRFLOW__DATABASE__SQL_ALCHEMY_CONN_ASYNC`, `AIRFLOW__CORE__FERNET_KEY`, `AIRFLOW__API_AUTH__JWT_SECRET`, `AIRFLOW__API__SECRET_KEY`; the two URLs must identify the same Airflow database/login. No admin credentials. |
| Secret `airflow-admin` | `AIRFLOW_ADMIN_USERNAME`, `AIRFLOW_ADMIN_PASSWORD`; read only by the init container. Existing administrator passwords are preserved on restart. |
| ConfigMap `airflow-db-ca` | Key `ca.crt`: the actual PostgreSQL issuing CA, mounted at `/etc/airflow-db-ca/ca.crt`. Do not assume the MLflow HTTPS CA also signs PostgreSQL. |
| Existing Secret `mlflow-proxy-auth` | Keys `username`, `password`, referenced only by the scheduler/task runner. |
| Existing ConfigMap `mlflow-private-ca` | Key `ca.crt`, mounted read-only; HTTPS verification stays enabled. |

Use `scripts/airflow_runtime.py prepare-secret` with `AIRFLOW_DATABASE_HOST` set
to the approved certificate hostname (and optional `AIRFLOW_DATABASE_PORT`) to
prepare both database URLs and stable keys. This operation does not contact the
database. The regular URL uses `sslmode=verify-full` and `sslrootcert`; the async
URL uses `ssl=verify-full` with `PGSSLROOTCERT` from the ConfigMap. Keep the same
keys on all components and across restarts. Do not regenerate working credentials.

For **future approved** Kubernetes Secret creation from that protected file, use
Bash process substitution to keep credentials out of arguments and console output:

```bash
# Cloud writes: do not run until approved and the protected file is reviewed.
kubectl --context aks-azure-mlops -n default create secret generic airflow-runtime \
  --from-env-file=<(rg -v '^AIRFLOW_ADMIN_' .env.airflow.local)
kubectl --context aks-azure-mlops -n default create secret generic airflow-admin \
  --from-env-file=<(rg '^AIRFLOW_ADMIN_' .env.airflow.local)
```

These `create` commands refuse to overwrite an existing Secret. The additional
`PGSSLROOTCERT` generated in the runtime file matches the ConfigMap value. Do not
put the complete generated file into the runtime Secret: it also contains the
administrator password. The init container does not need any `PGUSER` or
`PGPASSWORD` values.

Database creation remains an approved operator action using the existing helper's
`prepare-database` operation, not a startup action. Its administration connection
must address the **same approved server/port** as the generated Airflow URL, use
verified TLS (`PGSSLMODE=verify-full`, approved `PGSSLROOTCERT`), and receive
administrator credentials out of band. The helper refuses existing `airflow`
names, creates a non-superuser login with no database/role creation rights and a
12-connection cap, and revokes PUBLIC access to only the new Airflow database.
It does not alter the MLflow database or login. Do not drop/recreate existing
roles/databases to bypass a refusal. The Deployment only migrates this isolated
Airflow metadata after it exists.

The current repository's PostgreSQL Compose service is internal to the MLflow VM
Docker network and publishes no PostgreSQL port. A working MLflow database does
not establish an AKS-routable, certificate-verified PostgreSQL endpoint. Confirm
private routing, DNS, server certificate, `pg_hba.conf`, firewall rules, and
available database connections first. No PostgreSQL exposure, TLS configuration,
VM service, or networking was changed here. If making an approved private endpoint
would require infrastructure changes, stop and obtain separate authorization;
these manifests alone do not solve that prerequisite.

#### Read-only AKS capacity and prerequisite checks

The AKS API reported one Ready, schedulable Linux node running Kubernetes
**v1.36.4**, matching the runtime's `kubectl` version. These observations are a
snapshot from 2026-10-29, not a reservation or a guarantee at deployment time.
All nonterminal assigned Pods, including system Pods, were counted using the
larger of summed application requests and the largest init-container request,
plus Pod overhead.

| Resource | Node allocatable | Existing requests | Remaining | Airflow requests |
| --- | ---: | ---: | ---: | ---: |
| CPU | 1,900m | 1,777m | 123m | 600m |
| Memory | 5,793.54 MiB | 4,618 MiB | 1,175.54 MiB | 2,304 MiB |

**Capacity gate: FAIL.** Airflow is short by **477m CPU and 1,128.46 MiB memory**
before any new training driver. Reserve an additional **100m CPU and 512 MiB**
for the unchanged training Job, plus operating headroom. Observed usage was
838m CPU / 2,986 MiB memory; low current usage does not override Kubernetes
request-based scheduling. Runtime limits total 2.5 CPUs and 3,840 MiB; requests
are planning estimates, and peak use with data preparation/probe overhead still
requires validation. No resources were resized, stopped, or restarted to fit.

The existing `managed-csi` storage class uses Standard SSD and
`WaitForFirstConsumer`. `mlflow-private-ca` and `mlflow-proxy-auth` exist. The
Airflow Deployment, service account, database CA ConfigMap, and two Secrets do not
yet exist. Resource existence checks printed names only and did not display
Secret values. The new workload federation, PostgreSQL reachability/certificate,
Blob permissions for the new subject, image publication/ACR pull permission, and
eventual peak database connections remain prerequisites. No namespace ResourceQuota
or LimitRange was present. The disk CSI driver reported four attachment slots
and no current VolumeAttachments; recheck at deployment time. No live database
write or Azure-side identity operation was attempted.

#### Local validation and the next deployment step

Run the offline manifest checks without Docker, Azure, or training:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  .venv/bin/python -B -m pytest tests/test_airflow_manifests.py -q -p no:cacheprovider
```

For local Kubernetes parsing/schema validation, the following command reads API
discovery/schema from AKS but performs **client** dry-run only. It does not run
admission webhooks, create a claim, schedule Pods, or test missing Secrets:

```bash
kubectl --context aks-azure-mlops --request-timeout=30s create \
  --dry-run=client --validate=strict -f k8s/airflow-aks.yaml -o yaml \
  > /tmp/airflow-aks-expanded.yaml
```

Validation: **60 passed, 1 skipped** across `test_airflow_manifests.py`,
`test_airflow_dag.py`, and `test_airflow_runtime.py`. The 11 new offline tests
cover resource scope, shared persistence/single-scheduler rollout, bootstrap and
credential separation, namespaced RBAC, identity configuration, private API
routing, CA/MLflow mounts, health probes, and explicit resource budgets. The skip
is the already-validated opt-in Docker image check; the image was not rebuilt or
retested. Strict Kubernetes client validation passed for all seven objects.
Checksums confirmed existing runtime, DAG, Kubernetes, and Terraform files were
unchanged. No training or service restart occurred.

The exact next step is to review and approve a capacity/private-database-access
plan and the missing inputs above. **Do not apply this draft to the current
node.** After separate approval and prerequisite completion, publish the already
validated image to the exact ACR reference in the manifest, verify pull access,
and review a server-side dry-run for **only** `k8s/airflow-aks.yaml`. Applying
that single file would create the disk, RBAC, Service, and Airflow Pod; its init
container would migrate the Airflow database. Never apply the entire `k8s/`
directory: it also contains a training Job. Keep the DAG paused and validate
health, zero runs/import errors, API authentication, and read-only connectivity
before requesting any training trigger. No publication or deployment occurred.

## Phase 8: Containerize the application with Docker

Docker packages an application and the software it needs into an **image**. A **container** is a running instance of that image. The image makes this project's Python environment consistent across machines. Later, Kubernetes can run the same image in managed containers; this phase does not deploy it.

The local API image uses `Dockerfile.local.api`. It includes the runtime dependencies for the local MLflow-backed prediction service. The root `Dockerfile` packages the standalone Render API and frontend.

Build the local image from the project root:

```bash
docker build -f Dockerfile.local.api -t azure-mlops .
```

Run the basic application command:

```bash
docker run --rm azure-mlops
```

It should print the same three lines as `python src/main.py`:

```text
Project: Azure MLOps Pipeline
Phase: 1
Status: Python setup successful
```

Docker sends the container's standard output to the terminal. For a container that is running in the background, use `docker logs <container_name_or_id>` to read its output. The basic command above uses `--rm`, so Docker removes that stopped container after it exits.

### Run a small Ray training job

Generate and preprocess the data on the host first if `data/processed_sales.csv` does not exist. Then create local output folders and run the existing Ray CLI for three SKUs:

```bash
mkdir -p models results
docker run --rm \
  --cpus=2 \
  --memory=4g \
  --shm-size=1g \
  --volume "$PWD/data:/app/data:ro" \
  --volume "$PWD/models:/app/models" \
  --volume "$PWD/results:/app/results" \
  azure-mlops \
  python src/train_parallel.py --sku-limit 3 --cpu-budget 2
```

The read-only data mount gives the container its processed input. The writable model and results mounts save files back into the host's `models/` and `results/` directories. `--shm-size=1g` gives Ray shared memory for its local object store; the CPU and memory limits keep this small test bounded. The command uses the existing `--sku-limit 3` option and does not enable MLflow logging.

The training integration reads `MLFLOW_TRACKING_URI` from the environment when MLflow logging is enabled. Pass it with `--env MLFLOW_TRACKING_URI=...`. Remember that `127.0.0.1` inside a container points to that container, not the Ubuntu host. On Docker Desktop, `host.docker.internal` usually identifies the host. On Linux, add `--add-host=host.docker.internal:host-gateway` and use `http://host.docker.internal:5000`; do not add `--mlflow` unless the MLflow server is reachable there. The training job works without MLflow logging.

Docker builds and runs the image only on this machine. No registry push is needed. Phase 9 loads this local image into Minikube and runs its default command in a Kubernetes Job.

## Phase 9: Run a Kubernetes Job in Minikube

Kubernetes runs and manages containers. Minikube creates a small Kubernetes cluster on a local machine for learning and testing. A **Pod** is the smallest Kubernetes unit that runs one or more containers. A **Job** creates a Pod to run a task to completion, which suits this batch-style test: it runs the Docker image's default command once and records whether it succeeded. This Job only prints the application's status; it does not start training, Ray, Airflow, or MLflow.

Kubernetes runs the same Docker image built in Phase 8. Load that local image into Minikube so Kubernetes can use it without downloading it from a registry. The manifest at `k8s/job.yaml` sets `imagePullPolicy: Never`, so it uses the image loaded into the Minikube node and will not try to pull it from Docker Hub or Azure Container Registry.

Start Minikube and load the image:

```bash
minikube start
minikube image load azure-mlops
```

Validate the manifest with the cluster's API, then create the Job:

```bash
minikube kubectl -- apply --dry-run=client -f k8s/job.yaml
minikube kubectl -- apply -f k8s/job.yaml
```

Check the Job and its Pod, wait for successful completion, and read the container logs:

```bash
minikube kubectl -- get job mlops-test-job
minikube kubectl -- get pods -l job-name=mlops-test-job
minikube kubectl -- wait --for=condition=complete job/mlops-test-job --timeout=120s
POD_NAME=$(minikube kubectl -- get pods -l job-name=mlops-test-job -o jsonpath='{.items[0].metadata.name}')
minikube kubectl -- logs "$POD_NAME"
```

The Pod logs should contain the three lines from `python src/main.py`. The `wait` command returns successfully only when Kubernetes reports the Job as complete. To remove the completed Job and its Pod:

```bash
minikube kubectl -- delete -f k8s/job.yaml
```

The manifest requests 100 millicores of CPU and 128 MiB of memory, with limits of 500 millicores and 512 MiB. These small values are enough for the status-printing application. Using an image reference in a Job is the basic pattern Kubernetes can later use to run batch workloads. Ray cluster setup is documented in Phase 10 below.

## Phase 10: Run a Ray cluster on Minikube

KubeRay is the Kubernetes operator that understands Ray. You create a `RayCluster` custom resource describing the cluster you want, and the KubeRay operator creates and maintains the Kubernetes Pods and Services to match it.

The **Ray Head** is the cluster coordinator. It runs Ray's control services and dashboard, and it can also run tasks. A **Ray Worker** joins the head and provides additional resources for Ray tasks. This cluster has one head Pod and one worker Pod, with autoscaling disabled and one CPU limit per Pod. The dashboard is available only through an internal Kubernetes Service. The port-forward command below makes it reachable from your machine without publishing it outside.

The existing project Docker image already installs Ray and the project's Python training dependencies. Ray is pinned to 2.59.0 to match the local project environment, and `wget` is installed because KubeRay operators use it for container health checks. KubeRay supplies a `ray start` command when it launches each Pod, so the image's normal application `CMD` does not need to start Ray itself. The same image and Python 3.13 environment run on the head and worker. This also makes XGBoost dependencies available on both nodes for a later phase; this phase only checks cluster health and does not run training.

Each Pod requests 768 MiB and is limited to 1 GiB of memory. Ray gets 256 MiB for its object store and 384 MiB for task and actor memory, leaving the remainder for Ray services and the operating system inside the 1 GiB container limit. A 256 MiB memory-backed `/dev/shm` volume gives Ray the shared memory space it needs for that object store. Both Pods request 500 millicores and can use up to one CPU. Start Minikube with at least 2 CPUs and 4 GiB of memory so both Pods can be scheduled alongside Kubernetes system services.

Build the image and start Minikube from the project root:

```bash
docker build -f Dockerfile.local.training -t azure-mlops-ray:2.59.0 .
minikube start --cpus=2 --memory=4096
minikube image load azure-mlops-ray:2.59.0
```

The KubeRay operator and its `RayCluster` custom resource definition (CRD) must already be installed in Minikube. First ask Kubernetes to validate the resource without creating it, then apply it:

```bash
minikube kubectl -- apply --dry-run=server -f k8s/ray-cluster.yaml
minikube kubectl -- apply -f k8s/ray-cluster.yaml
```

Wait for both Pods to become Ready and inspect the cluster and Pods:

```bash
minikube kubectl -- get raycluster mlops-ray
minikube kubectl -- wait --for=condition=Ready pod -l ray.io/cluster=mlops-ray --timeout=300s
minikube kubectl -- get pods -l ray.io/cluster=mlops-ray -o wide
```

Read head and worker logs. The names come from KubeRay labels, so there is no need to guess the generated Pod names:

```bash
HEAD_POD=$(minikube kubectl -- get pods -l ray.io/cluster=mlops-ray,ray.io/node-type=head -o jsonpath='{.items[0].metadata.name}')
WORKER_POD=$(minikube kubectl -- get pods -l ray.io/cluster=mlops-ray,ray.io/node-type=worker -o jsonpath='{.items[0].metadata.name}')
minikube kubectl -- logs "$HEAD_POD" -c ray-head
minikube kubectl -- logs "$WORKER_POD" -c ray-worker
```

Verify that both Ray nodes are alive and that the cluster advertises CPU capacity (expected total: 2 CPUs):

```bash
minikube kubectl -- exec "$HEAD_POD" -c ray-head -- python -c 'import ray; ray.init(address="auto"); print(ray.nodes()); print(ray.cluster_resources())'
```

View the dashboard locally. Keep this terminal open while using `http://127.0.0.1:8265` in a browser:

```bash
minikube kubectl -- port-forward svc/mlops-ray-head-svc 8265:8265
```

Remove this cluster and its Pods when finished:

```bash
minikube kubectl -- delete -f k8s/ray-cluster.yaml
```

This removes the RayCluster only; Minikube and the KubeRay operator remain installed for later local work.


## Training safety and pipeline run IDs

Existing local training commands still work. Each execution generates a unique run ID,
prints it with the metrics path, and saves models and metrics in a separate run directory.
The returned metrics DataFrame includes a `pipeline_run_id` column. Historical flat-path
outputs remain untouched; consumers should use the new run-specific paths.

For a meaningful ID, pass `--run-id local_test_001` or set `MLOPS_RUN_ID`.
Python callers can pass `run_id="local_test_001"` to either trainer or the benchmark.
Use a new ID for every execution: an existing model run directory or metrics file is
rejected, and Azure training uploads use `overwrite=False`. The Airflow training task
passes its generated ID to verification and MLflow so verification checks that execution.
Comparison CSV files share the parallel training run ID.

SKU IDs and run IDs must start with a letter or number and contain only letters,
numbers, underscores, and hyphens (at most 128 characters). Training rejects missing
SKU IDs, duplicate SKU/date records, invalid or missing dates, unknown split labels,
and nonfinite or negative sales targets. Python callers must supply a datetime date
column; the existing CSV entry points already parse dates.

Blob downloads stream into a temporary file beside the destination. Only a completed
download replaces the destination; failed downloads preserve any existing file and
remove their temporary file. No Azure resource creation is involved.


## Local MLflow model packaging and Model Registry

The existing training commands and raw `.joblib` artifacts are preserved.
MLflow is pinned to 3.17.2. Tracking remains optional:

- `--mlflow`: record parameters, metrics, tags, and the existing `.joblib` artifact.
- `--log-mlflow-model`: also log a native XGBoost model, a feature example from
  training rows, an input/output signature, and pinned model dependencies. This
  flag enables tracking without registering a model.
- `--register-model`: enable tracking and model packaging, create a new version
  under a stable name such as `sku_sales_SKU_001`, and point its `candidate`
  alias to that version. It never creates or changes a `champion` alias.

Both sequential and parallel trainers accept these flags. Python callers can use
`log_mlflow_model=True` or `register_model=True`. Ray workers continue to train;
the driver performs MLflow logging and registration after collecting results.
The existing Airflow DAG only enables `--mlflow`, so registration stays opt-in.

Runs record the packaged model URI and, when registered, the registered model
name, version, and version-specific URI. A registered candidate can be loaded with
`mlflow.xgboost.load_model("models:/sku_sales_SKU_001@candidate")` using the same
tracking/registry store. The existing raw model file is still logged separately.

`get_model_comparison_tags(sku_data, FEATURE_COLUMNS)` computes fingerprints for
one SKU's dated dataset values, ordered feature names/types, and dated split
labels. Trainers attach these tags whenever tracking is enabled.
`select_best_model(runs, sku_id, comparison_tags)` accepts MLflow Run objects and
returns the compatible finished run with the lowest validation RMSE, or `None`
when no valid candidate exists. Equal RMSE values are resolved by ascending run ID.
It ignores test metrics and does not modify any alias. The latest candidate alias
and the best historical validation result are therefore separate concepts.
Missing fingerprints, different datasets/schemas/splits, failed runs, and
undefined or negative validation RMSE values are excluded. Older runs remain
readable and are excluded from selection when comparison metadata is absent.
Selection requires a complete expected fingerprint set; it never guesses
compatibility from SKU alone.

Run the isolated local registry checks:

```bash
PYTHONDONTWRITEBYTECODE=1 MLOPS_STORAGE_BACKEND=local RAY_ADDRESS=local \
  python -m pytest tests/test_mlflow_tracking.py -q -p no:cacheprovider
```

Tests create temporary SQLite databases and explicit temporary artifact roots.
They reuse a small module-scoped trained fixture for packaging/reload checks;
the existing trainer integration checks use only small synthetic datasets.
No Azure access or tracking server is needed. Existing `mlflow.db`, models, and
artifacts are not used as test outputs. To run only tests that do not start a
local Ray process, add `-k 'not parallel_training_logs_runs_from_driver'`.

For a separate local experiment, configure `MLFLOW_TRACKING_URI` to a new SQLite
file and create its experiment with an explicit local artifact directory. Do not
point validation commands at the existing database. Remote AKS tracking still
requires an approved reachable MLflow server, PostgreSQL metadata backend, and
Azure artifact configuration; this local implementation provisions none of them.


## Isolated local MLflow and PostgreSQL containers

`compose.yaml` runs PostgreSQL 16 and MLflow 3.17.2 as separate services. PostgreSQL
has no host port. MLflow is published only at `http://127.0.0.1:5000`.
PostgreSQL uses an internal network; MLflow also has a frontend network for its
loopback port. Telemetry and background job execution are disabled; experiment
tracking and model registration do not need the background job workers. This is a local,
unauthenticated development endpoint, not the future shared VM deployment.

The Compose project is named `azure_mlops_mlflow_local`. Its PostgreSQL data and
MLflow artifacts use separate named volumes; no project database or artifact folder
is mounted. `mlflow.db`, `mlruns/`, `mlartifacts/`, and existing models remain
untouched. PostgreSQL has a readiness check; MLflow starts after it is healthy and
has its own HTTP health check. The server runs as a non-root user with one worker. Its 2 GiB memory limit
reflects local startup validation; PostgreSQL is limited to 512 MiB.

PostgreSQL stores the experiment, run, parameter, metric, and registry records.
The artifact volume stores the actual model files, served through MLflow's HTTP
endpoint. Keeping both volumes preserves both parts of an experiment. This follows
the [MLflow tracking server storage configuration](https://www.mlflow.org/docs/latest/self-hosting/architecture/tracking-server/).

A generated `.env.mlflow.local` file contains local credentials with mode 0600.
It is ignored by Git and Docker. To prepare another isolated installation, generate
its file once without replacing an existing file:

```bash
python3 - <<'PYENV'
import os
from pathlib import Path
import secrets

path = Path('.env.mlflow.local')
with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'w') as output:
    output.write('POSTGRES_DB=mlflow_local\nPOSTGRES_USER=mlflow_local\n')
    output.write('POSTGRES_PASSWORD=' + secrets.token_urlsafe(32) + '\n')
PYENV
```

The database URL is built from environment variables using SQLAlchemy, which also
handles special characters in passwords. Credentials are not baked into the image.
PostgreSQL initialization credentials must be retained when reusing its volume;
changing the environment file does not reset an existing database password.

Build locally and start (no ACR interaction):

```bash
DOCKER_BUILDKIT=0 docker build --platform linux/amd64 \
  -f Dockerfile.mlflow -t azure-mlops-mlflow-local:3.17.2 .
docker compose --env-file .env.mlflow.local config --quiet
docker compose --env-file .env.mlflow.local up -d --no-build --pull never --wait --wait-timeout 240
```

The explicit build command works on a Docker installation without Buildx. Systems
with Buildx can instead use `docker compose --env-file .env.mlflow.local build`.
Use `config --quiet` to avoid printing resolved credentials.

Verify authenticated PostgreSQL access, then check the HTTP endpoint and open the UI:

```bash
docker compose --env-file .env.mlflow.local exec -T postgres \
  sh -c 'PGPASSWORD="$POSTGRES_PASSWORD" psql -h 127.0.0.1 -U "$POSTGRES_USER" -d "$POSTGRES_DB" -c "SELECT current_database(), 1 AS connection_ok;"'
curl --fail http://127.0.0.1:5000/health
curl --fail http://127.0.0.1:5000/version
xdg-open http://127.0.0.1:5000
```

You can also enter `http://127.0.0.1:5000` in a browser. Port 5000 must be free
before startup; stop any older local UI yourself if it uses that port.
The Compose mapping is fixed to loopback port 5000; an old `MLFLOW_LOCAL_PORT`
entry in the credential file is unused.

The optional HTTP tests reuse a trusted existing model; they never call `fit`.
They create a new validation-only experiment on this local server and use synthetic
inputs/metrics for checking connectivity, not reporting forecasting accuracy.
Provide a new state file path for each initial logging check:

```bash
export MLFLOW_SERVER_TEST_URI=http://127.0.0.1:5000
export MLFLOW_SERVER_TEST_STATE="/tmp/mlflow-compose-$(python3 -c 'import uuid; print(uuid.uuid4().hex)').json"
export MLFLOW_SERVER_TEST_MODEL="$PWD/models/SKU_001.joblib"
PYTHONDONTWRITEBYTECODE=1 MLFLOW_DISABLE_TELEMETRY=true MLFLOW_DISABLE_AGENT_HINT=1 \
  .venv/bin/python -m pytest tests/test_mlflow_server.py \
  -q -p no:cacheprovider -k logs_and_registers

docker compose --env-file .env.mlflow.local restart
docker compose --env-file .env.mlflow.local up -d --no-build --pull never --wait --wait-timeout 240
PYTHONDONTWRITEBYTECODE=1 MLFLOW_DISABLE_TELEMETRY=true MLFLOW_DISABLE_AGENT_HINT=1 \
  .venv/bin/python -m pytest tests/test_mlflow_server.py \
  -q -p no:cacheprovider -k preserves
```

The second test reads the saved experiment/run/model IDs, verifies parameters and
metrics, reloads the model by version and by its `candidate` alias, checks exact
prediction equality, and downloads/checks the raw artifact hash. Reuse that state file for
persistence checks after subsequent restarts. These tests skip during ordinary
unit-test runs when their explicit server settings are absent.

The focused regression checks below also avoid training. They cover tracking
configuration, input errors, model selection, comparison fingerprints, CLI flags,
and the HTTP tests' default opt-in behavior:

```bash
PYTHONDONTWRITEBYTECODE=1 MLFLOW_DISABLE_TELEMETRY=true MLFLOW_DISABLE_AGENT_HINT=1 \
  .venv/bin/python -m pytest tests/test_mlflow_server.py tests/test_mlflow_tracking.py \
  -q -p no:cacheprovider \
  -k 'server or tracking_configuration or missing_model_artifact or invalid_tracking_uri or selection or comparison_fingerprints or cli_keeps'
```

Run this command in a fresh terminal without `MLFLOW_SERVER_TEST_URI` or
`MLFLOW_SERVER_TEST_STATE` so the HTTP tests skip. The full training test suite is
outside this no-retraining validation.

Stop without removing containers or volumes, then start again when needed:

```bash
docker compose --env-file .env.mlflow.local stop
docker compose --env-file .env.mlflow.local start --wait --wait-timeout 240
```

Retain both named volumes and the credential file. No volume deletion is needed.

### Local validation result — 2026-10-27

- MLflow 3.17.2 and PostgreSQL 16.15: both containers healthy. Authenticated
  PostgreSQL queries succeeded from MLflow and through `psql`; `/health` returned
  `OK`, and `/version` returned `3.17.2`.
- Port inspection confirmed PostgreSQL has no published host port and MLflow is
  published only on `127.0.0.1:5000`.
- Existing `models/SKU_001.joblib` was reused without calling `fit`. The logging
  check passed experiment creation, parameters/metrics, native XGBoost packaging,
  model registration, and exact prediction equality through version and alias URIs.
- Experiment: `compose_validation_92b1516e7c9245b9972f4f87f1b952b0` (ID `2`).
  Run: `2342892dafba4468ab1c9d7edbe24eed`.
  Registered model: `sku_sales_SKU_001`, version `2`, alias `candidate`.
- After `docker compose restart` and waiting for healthy services, the persistence
  check passed with the same experiment/run/version, parameters, metrics, alias,
  prediction values, and raw artifact SHA-256. Both named volumes were retained.
- Results: logging check **1 passed**; post-restart persistence **1 passed**;
  focused regression checks **20 passed, 2 skipped, 14 deselected**. The two skips
  are the opt-in HTTP checks when server settings are absent. Nonfatal Pandas and
  SQLAlchemy dependency deprecation warnings appeared. The full training suite
  was not rerun to avoid retraining.
- SHA-256 manifests confirmed all **266** original files across `mlflow.db`,
  `mlruns/`, `mlartifacts/`, and `models/` remained unchanged, with no additions or
  removals. No Azure, AKS, Ray Pods, or ACR operations were performed.
- Validation state and the original-file manifest are in
  `/tmp/mlflow-postgres-validation-yw6mddkc/`; keep `state.json` to repeat the
  read-only persistence check. Temporary files are outside source control.
- Files changed for this continuation: `compose.yaml`,
  `tests/test_mlflow_server.py`, and this README. The existing `Dockerfile.mlflow`,
  credential file, local image, and named volumes were reused.

### Future Azure VM changes (not deployed)

- Put PostgreSQL's data on the approved persistent managed disk, mounted before
  starting the database container. Back up with `pg_dump` and test restoration.
- Keep PostgreSQL private and introduce a restricted application database user;
  the local bootstrap account is only for this isolated development setup.
- Configure MLflow artifact proxying with destination
  `wasbs://<container>@<storage-account>.blob.core.windows.net/mlflow`, preserving
  all current model/output prefixes and local history. Initialize the cloud
  experiment with the correct proxied artifact root; do not copy local absolute
  filesystem paths into its configuration.
- Add pinned Azure SDK dependencies to the future server image and assign the VM
  managed identity appropriate container-scoped Blob permissions. No storage keys
  are required. The local stack has no Azure SDK credentials or Azure artifact destination;
  enable the approved VM identity and server egress for the cloud environment.
- Provide private HTTPS connectivity from AKS, certificate trust, MLflow
  authentication, and runtime-injected credentials. Do not expose ports 5000 or
  5432 publicly. A VM TLS proxy can reach `mlflow:5000` on the frontend network
  and publish 443 only on the approved private endpoint. Configure that hostname
  in MLflow allowed hosts and trust its CA in the training driver. Use an approved
  administration tunnel or private access for UI use.
- Let Terraform manage the approved VM, disk, NIC/subnet/NSG, identity, and role
  assignments. Bootstrap the containers only after disk mounts and secret
  injection are ready. Keep passwords out of source, images, logs, and Terraform
  outputs or state. Generate and inject credentials during protected runtime
  bootstrap rather than passing secret values through Terraform.
- Configure the training driver's tracking/registry URI and registration flag only
  after connectivity and artifact round-trip checks pass. Do not alter Ray Pod
  resources or rerun training as part of this local validation.

## Terraform preparation for private MLflow infrastructure

Prepared and reviewed on 2026-10-27. This phase changes configuration and documentation
only. No Azure resources, VM commands, Docker deployments, AKS changes, Pod restarts,
or training runs were executed. The local Compose files, Dockerfile, credentials,
data, and models are unchanged. Infrastructure approval does not deploy MLflow.

The saved plan proposes **19 additions, 0 changes, 0 deletions**. These are the
previous nine resources plus two peerings, four NAT resources, and four private DNS
resources. The existing AKS cluster, VNet, subnets, NSG, routes, ACR, storage account,
and resource groups remain outside Terraform ownership. One new peering child would
be added beneath the existing AKS VNet after approval; it is the only planned write
in the AKS node resource group. No existing resources are imported or replaced.

### Files and responsibilities

| File | What changed and why |
| --- | --- |
| `terraform/main.tf` | Reads the AKS VNet/subnet, adds private peering and DNS, provides explicit outbound NAT, narrows NSG access, assigns a static private IP, and explicitly enables VM Agent/extensions for Run Command |
| `terraform/variables.tf` | Adds existing network names and a private DNS zone name; all inputs can be overridden with `TF_VAR_...` environment variables |
| `terraform/outputs.tf` | Adds the planned HTTPS URL, NAT outbound address, and new network resource IDs |
| `terraform/network.tftest.hcl` | A mocked plan checks the security boundaries locally without Azure credentials or resource creation |
| `README.md` | Records the design, operational prerequisites, checks, costs, and approval boundary |

No database passwords, tokens, private keys, bootstrap scripts, container deployments,
or TLS configuration are placed in Terraform. Provider registration remains disabled
(`resource_provider_registrations = "none"`) so planning does not register providers.
The existing public SSH key input remains required by VM provisioning; it does not
open SSH. `.gitignore` already excludes state, plans, local variable files, and secrets.

### Verified networking and peering design

Read-only Azure queries confirmed the following live configuration:

| Network | Address range | Finding |
| --- | --- | --- |
| Existing `aks-vnet-10239837` | `10.224.0.0/12` | South India; Azure-provided DNS; no peerings |
| Existing `aks-subnet` | `10.224.0.0/16` | Existing NSG has default rules only; no associated route table |
| Existing `aks-appgateway` | `10.238.0.0/24` | Delegated subnet; unchanged |
| Existing `aks-virtualkubelet` | `10.239.0.0/16` | Delegated subnet; unchanged |
| AKS overlay pods | `10.244.0.0/16` | Azure CNI Overlay; outbound type `loadBalancer` |
| AKS services | `10.0.0.0/16` | Cluster DNS IP `10.0.0.10` |
| Planned `vnet-mlflow` | `10.20.0.0/24` | Separate VNet |
| Planned `snet-mlflow` | `10.20.0.0/27` | Default outbound access disabled; static VM IP `10.20.0.4` |

Python's `ipaddress` checks confirmed that the new subnet fits its VNet and that
neither overlaps any observed VNet, pod, or service range. Only one existing VNet
was returned in the current subscription. Recheck if other connected networks are
introduced; networks outside this subscription were not inventoried.

Two new `azurerm_virtual_network_peering` resources connect the VNets:
`mlflow-to-aks` in `rg-azure-mlops`, and `aks-to-mlflow` in
`MC_rg-azure-mlops_aks-azure-mlops_southindia`. Both allow direct VNet access, with
forwarded traffic, gateway transit, and remote gateways disabled. Apply them
sequentially, as expressed by the Terraform dependency. Peering adds system routes
between VNet ranges; no UDR, gateway, AKS route table, or AKS NSG edits are needed.
The deployment identity needs peering permissions on both VNets, DNS-link join
permissions on the existing VNet, and the existing role-assignment permissions.
The plan does not prove that all future write permissions will succeed.

Azure CNI Overlay translates traffic leaving AKS to the node private IP. Therefore,
the inbound allow uses the existing node subnet, `10.224.0.0/16`, rather than the pod
CIDR. The existing AKS default outbound VNet rule permits this path after peering.
NSGs are stateful, so replies to allowed connections do not need a separate allow.
See [Azure CNI Overlay](https://learn.microsoft.com/en-us/azure/aks/concepts-network-azure-cni-overlay)
and [VNet peering](https://learn.microsoft.com/en-us/azure/virtual-network/virtual-network-manage-peering).

Private DNS comprises a new `mlflow.internal` zone, an A record
`tracking.mlflow.internal -> 10.20.0.4` with a 300-second TTL, and resolution-only
links to both VNets. Autoregistration is disabled, so AKS nodes are not registered
or renamed. No private zones currently exist in this subscription. Peering alone
does not provide cross-VNet hostname resolution; these links allow Azure DNS to
answer in both VNets. AKS CoreDNS normally forwards external names through the node
resolver. Custom CoreDNS forwarding and an actual Pod DNS query have not been
verified; check these during the later approved connectivity test. No paid DNS
Private Resolver is needed with the observed Azure-provided DNS configuration.
See [private DNS VNet links](https://learn.microsoft.com/en-us/azure/dns/private-dns-virtual-network-links).

### Required NSG rules and outbound access

All custom rules below apply only to the new MLflow subnet. Lower priorities run
first. Source ports are unrestricted to permit normal client ephemeral ports.

| Direction / priority | Source | Destination | Protocol / port | Action and reason |
| --- | --- | --- | --- | --- |
| Inbound / 100 | AKS node subnet `10.224.0.0/16` | VM `10.20.0.4` | TCP 443 | Allow private HTTPS |
| Inbound / 200 | Any | Any | Any | Deny everything else, including 22, 5000, and 5432 |
| Outbound / 100 | MLflow subnet | `AzurePlatformDNS` | UDP/TCP 53 | Allow Azure DNS |
| Outbound / 110 | MLflow subnet | `168.63.129.16`, `169.254.169.254` | TCP 80, 32526 | Explicit platform/identity exception; the agent uses the first IP on both ports and identity uses the second on 80 |
| Outbound / 120 | MLflow subnet | `Internet` service tag | TCP 80, 443 | Allow package repositories, Run Command endpoints, image/dependency downloads, and Azure public HTTPS endpoints |
| Outbound / 200 | Any | Any | Any | Deny other initiated traffic, including lateral access into AKS |

The platform destinations have Azure-specific NSG exemptions; the explicit rule
documents intent and does not replace guest firewall requirements. A future guest
firewall must allow WireServer at `168.63.129.16:80,32526`, Azure DNS on 53, and
managed identity metadata at `169.254.169.254:80`. Run Command also requires outbound
HTTPS to Azure public endpoints. Allowing HTTP/HTTPS to the Internet includes these
endpoints; it is port filtering, not a domain allowlist. A proxy or firewall for
FQDN filtering would be a separate design and cost.
See [Azure platform IP requirements](https://learn.microsoft.com/en-us/azure/virtual-network/what-is-ip-address-168-63-129-16)
and [Run Command requirements](https://learn.microsoft.com/en-us/azure/virtual-machines/linux/run-command).

A dedicated Standard NAT gateway provides outbound connectivity for this private
subnet. Its four Terraform resources are the gateway, one Standard static public
IP, the gateway/IP association, and the subnet/gateway association. **The public IP
belongs only to NAT; the VM NIC has no public IP.** NAT accepts replies to outbound
connections and cannot publish an inbound VM service. Peering cannot reuse the AKS
outbound load balancer. NAT needs no custom route table and is ready before VM
creation through explicit dependencies. See [NAT Gateway](https://learn.microsoft.com/en-us/azure/nat-gateway/nat-overview).

### Recommended administration, file delivery, and secrets

Use Azure **Action Run Command** through `az vm run-command invoke` for occasional
noninteractive administration. It avoids a Bastion host, VPN gateway, public SSH,
and their standing administration costs. Run Command executes through the VM Agent
and is privileged access: restrict operators to this VM using a custom role with
`Microsoft.Compute/virtualMachines/runCommand/action`, VM read permissions, and
only the additional read operations they need. Listing built-in commands needs
`Microsoft.Compute/locations/runCommands/read` at subscription scope. Microsoft's
documentation also lists `Microsoft.Compute/virtualMachines/runCommands/write`
for Run Command management; do not confuse managed Run Command resources with the
action invoke operation. A VM-scoped Virtual Machine Contributor role is a broader
fallback; do not grant Contributor on the AKS resource group just for administration.
See the [Azure CLI action](https://learn.microsoft.com/en-us/cli/azure/vm/run-command#az-vm-run-command-invoke)
and [Compute permissions](https://learn.microsoft.com/en-us/azure/role-based-access-control/permissions/compute).

Ubuntu 22.04 LTS is supported. The Canonical Azure image includes the Linux agent;
Terraform explicitly sets `provision_vm_agent = true` and
`allow_extension_operations = true`. After approved provisioning, verify the agent
reports Ready with `az vm get-instance-view` before invoking commands. Inside the
VM, check `systemctl is-active walinuxagent`, its extension support, and connectivity.
These runtime checks cannot run before the VM exists. Run Command is not an
interactive terminal or UI tunnel; scripts cannot prompt, only one action command
runs at a time, output is limited to 4 KiB, and the timeout is 90 minutes. Keep
operations short, repeatable, and check the guest script exit status as well as the
Azure operation status. See the [Linux agent](https://learn.microsoft.com/en-us/azure/virtual-machines/extensions/agent-linux)
and [Action Run Command limits](https://learn.microsoft.com/en-us/azure/virtual-machines/linux/run-command).

During a separately approved VM bootstrap:

1. Install Docker Engine and the Compose plugin from Docker's signed Ubuntu apt
   repository, choosing reviewed package versions. Use the official repository
   instructions rather than an unreviewed convenience script. Verify versions and
   the daemon without launching a test container. See [Docker's Ubuntu installation guide](https://docs.docker.com/engine/install/ubuntu/).
2. Deliver the small, reviewed nonsecret deployment files through a Run Command
   script supplied with `--scripts @<local-file>`. The script can carry a base64
   archive of only the selected Compose, Dockerfile, and configuration files, then
   verify their SHA-256 manifest before writing to `/opt/mlflow`. Base64 is transport
   encoding, not encryption; never include `.env`, TLS private keys, local databases,
   model files, Git history, or a full workspace archive. This path needs no new
   storage container, SAS token, upload permission, or inbound VM port. No bootstrap
   script or archive has been created in this preparation phase.
3. For the simplest initial delivery, build the reviewed server image on the VM
   from its delivered Dockerfile and pull PostgreSQL's reviewed image. This needs
   HTTPS to Docker Hub and its CDN/auth endpoints, `download.docker.com`, PyPI and
   package hosts, plus HTTP/HTTPS to Ubuntu repositories. No ACR change or `AcrPull`
   grant is required by this approach. A future approved prebuilt ACR image would
   need a separate least-privilege pull grant; the existing Blob role is insufficient.
4. Generate new database credentials on the VM using a cryptographic generator,
   write them atomically once to a root-owned mode-0600 runtime environment file
   under `/etc/mlflow`, and inject them through Compose environment variables.
   Preserve that file on reruns: changing the environment password alone does not
   change an initialized PostgreSQL database password. Do not reuse the local secret,
   echo secrets, enable shell tracing, put secrets in command parameters or Terraform,
   or return them through Run Command output. Treat Run Command script contents and
   logs as potentially visible to operators. Root/Docker administrators can inspect
   container environments. If a managed secret store is needed, separately approve
   Key Vault access using the VM identity; no vault or secret permissions are included.

The existing system-assigned VM identity already has a planned Storage Blob Data
Contributor grant scoped only to the existing `models` container. Use managed
identity, not storage keys, for later artifact proxying. The current storage account
allows authenticated access through public endpoints and disables anonymous blob
access. No storage network settings or data were changed.

### HTTPS and application readiness boundary

Terraform prepares `https://tracking.mlflow.internal`; it does not start a listener.
The existing local Compose file binds MLflow only to `127.0.0.1:5000`, publishes no
PostgreSQL port, uses local named volumes, and has no TLS proxy or authentication.
It cannot serve AKS HTTPS as-is. Keep this working local setup unchanged.

The next service phase must mount the attached PostgreSQL disk persistently before
starting the database, add a separate VM Compose configuration, configure private
443 TLS termination and authentication, permit the private hostname in MLflow's
allowed hosts, and install the Azure artifact dependencies. Use an internal CA for
`tracking.mlflow.internal` and install its trust in the AKS client; a public CA will
not issue for this private internal name. Keep MLflow HTTP local/internal and
PostgreSQL internal to Compose. Provide the TLS private key and shared client
credentials through a protected secret-delivery process, never ordinary Run Command
parameters. Only then test Pod DNS, trusted HTTPS, authentication, and artifact
upload/download, and separately approve any training configuration change. No Ray
Pod changes or training runs are part of infrastructure preparation.

### Validation and reviewed resource count

Terraform 1.17.0 was downloaded from HashiCorp and its SHA-256 checksum verified;
the existing lock file and AzureRM 4.81.0 provider were reused. The following passed:

- `terraform -chdir=terraform fmt` and `fmt -check`.
- `terraform -chdir=terraform validate`.
- `terraform -chdir=terraform test`: one mocked plan run, with assertions for
  private-only administration, HTTPS sources, inbound/outbound denial, required
  egress exceptions, peering flags, private DNS, and blocked disk exports. No Azure
  API or real deployment is needed for this test.
- A live `terraform plan -input=false -lock=false -detailed-exitcode`: exit code 2
  means proposed changes, with **19 to add, 0 to change, 0 to destroy**.
- JSON plan review confirmed every managed action is a create, no existing AKS,
  storage, ACR, NSG, or route resource is updated/replaced, and the only new resource
  under the AKS node group is the outbound peering child. CIDR containment and
  nonoverlap were checked against live Azure data using Python `ipaddress`.

| Resource group in the plan | Terraform resource entries |
| --- | ---: |
| Original VM, VNet, subnet, NSG, subnet/NSG association, NIC, data disk, disk attachment, Blob role grant | 9 |
| Two VNet peering directions | 2 |
| NAT gateway, outbound public IP, and their two associations | 4 |
| Private DNS zone, A record, and two VNet links | 4 |
| **Total additions** | **19** |

The OS disk and managed identity remain part of the VM resource, not separate
Terraform entries. The data disk retains `prevent_destroy` and export denial;
these are not database backups. Plan success does not reserve capacity, validate
all future write permissions, or prove runtime connectivity/application health.

Local review artifacts are in `/tmp/mlflow-infra-review-hq4usivn/`:
`mlflow.tfplan` (saved plan), `plan.txt`, `plan.json`, and `review.json`. They are
outside version control and include subscription-specific resource IDs. The CLI is
`/tmp/mlflow-infra-review-hq4usivn/terraform`. Temporary paths may disappear; create
and review a fresh plan if that happens or the configuration/cloud state changes.
Terraform uses isolated local state, with no remote backend created. Protect and
back up the eventual state outside Git before subsequent changes.

### Estimated incremental costs

Microsoft's retail-pricing API was checked on 2026-10-27 for South India where
regional rates apply, using USD pay-as-you-go rates and 730 hours/month:

| Item | Rate | Monthly fixed estimate |
| --- | --- | ---: |
| Original B2als v2 VM | $0.053/hour | $38.69 |
| Original 32 GiB OS disk + 64 GiB data disk | $2.40 + $4.80/month | $7.20 |
| New Standard NAT gateway | $0.045/hour | $32.85 |
| New Standard NAT public IP | $0.005/hour | $3.65 |
| New private DNS zone | $0.50/month | $0.50 |
| **Additional fixed cost beyond the previous plan** | | **$37.00** |
| **Total new MLflow infrastructure fixed cost** | | **$82.89** |

Usage adds NAT data processing at $0.045/GB, private DNS queries at $0.40/million,
and same-region peering at $0.01/GB at each end (about $0.02 per GB crossing once,
with response traffic counted separately). Disk operations, Blob capacity and
transactions, backups, applicable Internet bandwidth, tax, and currency conversion
are extra. No Bastion, VPN gateway, DNS Private Resolver, or Azure Firewall is
included. Existing AKS/ACR/storage charges are excluded. Run Command needs no
additional always-on administration resource.

NAT is a simple managed egress choice, not a claim of the lowest possible egress
price: a dedicated outbound-only Standard Load Balancer could lower fixed charges
but needs additional backend/rule configuration. Reusing AKS egress would require
changes to existing networking and is not proposed. NAT and its public IP continue
billing if the VM is deallocated. Future cleanup needs separate approval: preserve
and back up the database, then remove only resources owned by this isolated state,
including the new AKS-side peering child. Never delete either existing resource
group or remove the disk's deletion protection without explicit approval.

Sources: [Retail Prices API](https://learn.microsoft.com/en-us/rest/api/cost-management/retail-prices/azure-retail-prices),
[NAT pricing](https://azure.microsoft.com/en-us/pricing/details/azure-nat-gateway/),
[IP pricing](https://azure.microsoft.com/en-us/pricing/details/ip-addresses/),
[DNS pricing](https://azure.microsoft.com/en-us/pricing/details/dns/), and
[peering pricing](https://azure.microsoft.com/en-us/pricing/details/virtual-network/).

### Exact next deployment step — approval required

Stop here for explicit approval of the **19-resource infrastructure plan**, including
its NAT charges, the new AKS-side peering child, and private DNS links. No approval
is assumed. After approval, with the reviewed files unchanged, use the existing
Azure login and subscription selection, then apply this saved plan:

```bash
# Future action only: not executed. Requires explicit infrastructure approval.
export ARM_SUBSCRIPTION_ID="$(az account show --query id -o tsv)"
/tmp/mlflow-infra-review-hq4usivn/terraform -chdir=terraform apply \
  /tmp/mlflow-infra-review-hq4usivn/mlflow.tfplan
```

The saved plan includes the supplied SSH public key; it contains no application
secrets. Applying this plan provisions infrastructure only. After that, inspect VM
Agent readiness before requesting approval for VM bootstrap, disk setup, TLS,
secrets, and container deployment. Do not run bootstrap, deployment, or training
as an automatic continuation of Terraform provisioning.

## Cloud MLflow Compose preparation (2026-10-28)

This phase prepares files and validates them locally. The VM, Docker, mounted data
disk, VNet peering, private DNS, and container-scoped managed identity grant are
reported as already available. The earlier Terraform approval instructions above
are historical; this phase does not run Terraform or reapply that plan.

### Files and behavior

| File | Purpose |
| --- | --- |
| `compose.mlflow.cloud.yaml` | Separate cloud stack; never merge it with `compose.yaml` |
| `Dockerfile.mlflow.cloud` | MLflow 3.17.2, PostgreSQL driver, and Azure Blob/identity SDKs; runs MLflow as UID 10001 |
| `scripts/deploy_mlflow_vm.py` | Read-only VM checks by default; explicit `--deploy` generates initial credentials, pulls/builds images, and starts services |
| `tests/test_mlflow_cloud.py` | Local configuration and deployment safety tests; no Azure resources, training, or containers |
| `README.md` | Deployment commands, configuration, limitations, and future TLS/authentication work |

PostgreSQL 16 stores its database directly in `/mnt/postgres-data/postgresql`.
Compose refuses to create a missing host directory. PostgreSQL has no published
port and connects only to the internal `database` Docker network. MLflow joins
that network and a separate outbound network for Blob Storage and the VM's
managed identity endpoint. Only `127.0.0.1:5000` is published on the VM; a future
reverse proxy running on the VM can forward HTTPS requests to that address.

MLflow stores run metadata in PostgreSQL and proxies artifacts to
`wasbs://models@mlopsstoragegaurav2026.blob.core.windows.net/mlflow`. The
`--serve-artifacts` and `--artifacts-destination` options give new experiments
`mlflow-artifacts:/...` locations, so clients send artifacts through MLflow.
Do not set a direct Blob `--default-artifact-root` or explicitly create experiments
with Blob artifact locations. Existing experiments retain their recorded artifact
locations; switching server settings does not migrate old artifacts or metadata.
See [MLflow's artifact proxy configuration](https://mlflow.org/docs/latest/self-hosting/architecture/tracking-server/).

The cloud image adds `azure-storage-blob==12.31.0` and `azure-identity==1.26.0`,
which the local image does not include. MLflow's `DefaultAzureCredential` is
restricted to `ManagedIdentityCredential` with `AZURE_TOKEN_CREDENTIALS`.
No account key, connection string, SAS, Azure CLI login, or credential-directory
mount is used. The existing system-assigned VM identity is selected automatically.
See [MLflow's Azure artifact support](https://mlflow.org/docs/latest/self-hosting/architecture/artifact-store/#azure-blob-storage)
and [Azure's credential-chain selection](https://learn.microsoft.com/en-us/azure/developer/python/sdk/authentication/credential-chains).

Both services restart unless stopped, have health checks, and rotate Docker logs.
The PostgreSQL check runs an authenticated `SELECT 1`; the MLflow check requests
`/health`. These checks do not prove Blob access or HTTPS readiness. Restart
policies restart exited containers; they do not restart a process merely because
its health check reports unhealthy.

The existing `compose.yaml`, `Dockerfile.mlflow`, `.env.mlflow.local`, Terraform,
and tracking code are unchanged. Only local environment key names were inspected;
credentials were not printed. The local file contains `POSTGRES_DB`,
`POSTGRES_USER`, `POSTGRES_PASSWORD`, and `MLFLOW_LOCAL_PORT`. The cloud stack
does not use that file or its local port setting. `src/mlflow_tracking.py` already
accepts `MLFLOW_TRACKING_URI`. The Airflow DAG now uses the cloud HTTPS endpoint;
see Phase 7 for the current integration and deployment prerequisites.

### Cloud environment and database safety

The VM runtime file is `/etc/mlflow/mlflow.env`, owned by root with mode `0600`.
It stays outside the project and Docker build context. It must contain:

| Variable | Value/source |
| --- | --- |
| `POSTGRES_DB` | Generated as `mlflow` for a new database; match the existing database if reusing one |
| `POSTGRES_USER` | Generated as `mlflow` for a new database; match the existing database role if reusing one |
| `POSTGRES_PASSWORD` | Generated once on the VM using 32 random bytes; never returned in command output |
| `MLFLOW_ARTIFACTS_DESTINATION` | Optional; defaults to the exact Blob URI above |

The script uses an explicit environment file and clears inherited environment
overrides when invoking Docker. It never sources dotenv contents as shell code.
Do not print `docker compose config` or container inspection output with live
credentials; use `config --quiet`. Root and Docker administrators can still read
container environment variables, so restrict that access.

If the data directory is empty, the first explicit deployment creates the secret
file atomically without overwriting an existing file. PostgreSQL initializes only
when it is started later by that deployment. Reruns preserve the secret file and
data. If PostgreSQL 16 data exists but the secret file is absent, deployment stops;
securely restore the matching credentials first. Changing this file does not rotate
an initialized database password. Nonempty directories without `PG_VERSION`,
incomplete database markers, symlinked data directories, and other PostgreSQL major
versions are rejected. The script never formats disks, deletes data, runs `down`,
prunes volumes, or performs a database/schema upgrade. Existing databases should
have a verified backup before any later approved service deployment or upgrade.

### Exact future deployment commands

These commands are provided for a later, explicitly approved deployment. **They
were not executed against Azure in this preparation phase.** No public IP or SSH
is needed. Use the existing authorized Azure CLI login and subscription.

First, from this project directory, generate a small nonsecret delivery script.
It carries only four reviewed files, verifies their SHA-256 checksums on the VM,
and stages them under `/opt/mlflow`. Base64 is transport encoding, not encryption;
never add dotenv files, keys, databases, models, or a full repository archive.

```bash
python3 - <<'PY'
import base64
import hashlib
from pathlib import Path

names = ["compose.mlflow.cloud.yaml", "Dockerfile.mlflow.cloud",
         ".dockerignore", "scripts/deploy_mlflow_vm.py"]
payload = {}
for name in names:
    content = Path(name).read_bytes()
    payload[name] = (hashlib.sha256(content).hexdigest(),
                     base64.b64encode(content).decode("ascii"))
installer = '''import base64
import hashlib
import os
from pathlib import Path

if os.geteuid() != 0:
    raise SystemExit("Run Command must execute as root")
payload = PAYLOAD_LITERAL
decoded = {name: base64.b64decode(value[1], validate=True) for name, value in payload.items()}
for name, content in decoded.items():
    if hashlib.sha256(content).hexdigest() != payload[name][0]:
        raise SystemExit("Delivery checksum mismatch")
root = Path("/opt/mlflow")
for directory in (root, root / "scripts"):
    if directory.is_symlink():
        raise SystemExit("Refusing a symlinked deployment directory")
    directory.mkdir(mode=0o750, exist_ok=True)
    status = directory.stat()
    if status.st_uid != 0 or status.st_mode & 0o022:
        raise SystemExit("Deployment directories must be root-owned and not writable by others")
for name, content in decoded.items():
    target = root / name
    if target.is_symlink():
        raise SystemExit("Refusing a symlinked deployment file")
    target.write_bytes(content)
    target.chmod(0o640)
print("Reviewed deployment files staged; no containers started")
'''.replace("PAYLOAD_LITERAL", repr(payload))
destination = Path("/tmp/mlflow_cloud_run_command_install.sh")
destination.write_text("#!/bin/sh\nset -eu\numask 077\npython3 - <<'PY_INSTALL'\n"
                       + installer + "\nPY_INSTALL\n")
destination.chmod(0o600)
print("Prepared", destination)
PY
```

Review the generated delivery script, then, only after deployment is authorized:

```bash
# Future VM mutation: stage reviewed files; does not start services.
az vm run-command invoke \
  --resource-group rg-azure-mlops --name vm-mlflow \
  --command-id RunShellScript \
  --scripts @/tmp/mlflow_cloud_run_command_install.sh

# Future VM deployment: generates credentials only for a new database,
# pulls PostgreSQL, builds MLflow, and starts both containers.
az vm run-command invoke \
  --resource-group rg-azure-mlops --name vm-mlflow \
  --command-id RunShellScript \
  --scripts 'set -eu; python3 /opt/mlflow/scripts/deploy_mlflow_vm.py --deploy'

# Future read-only VM preflight, useful on subsequent runs.
az vm run-command invoke \
  --resource-group rg-azure-mlops --name vm-mlflow \
  --command-id RunShellScript \
  --scripts 'set -eu; python3 /opt/mlflow/scripts/deploy_mlflow_vm.py --check'
```

The equivalent deployment command inside the VM is
`sudo python3 /opt/mlflow/scripts/deploy_mlflow_vm.py --deploy`.
With no flag, the script checks only; on a fresh VM without a cloud environment
file this check reports that credentials are missing, without creating them.
The script serializes its executions with a file lock and waits up to 240 seconds
for container health. A failure never triggers destructive cleanup. Services that
started before a failure can remain running; investigate before retrying.

Run Command is privileged, noninteractive, and has limited output. Inspect the
guest exit status in the returned result, as well as the Azure operation status.
Docker output is captured and suppressed to avoid leaking interpolated credentials;
on failure, investigate locally as an authorized administrator and sanitize any
logs before sharing. See [Azure Action Run Command](https://learn.microsoft.com/en-us/azure/virtual-machines/linux/run-command).

### Remaining VM dependencies (historical cloud-stack preparation)

- Docker and Compose are reported installed. The script also needs Python 3.10+
  with its standard Linux library, an active local Docker socket, and all four
  staged files. It does not need Azure CLI inside the VM or a new registry.
- Before deployment, verify `/mnt/postgres-data` is the intended disk, its mount
  persists through reboot, and Docker starts after that mount. Docker's automatic
  restart bypasses the Python script's mount check; host boot ordering must ensure
  the data disk is mounted first. No `fstab` or systemd settings were changed here.
- Building needs outbound access to Docker Hub and its authentication/CDN hosts,
  PyPI, and Python package hosts. The MLflow container needs outbound HTTPS to
  `mlopsstoragegaurav2026.blob.core.windows.net` and HTTP to IMDS at
  `169.254.169.254`, with no proxy on the IMDS request. Its egress network gets
  explicit gateway priority. Container routing, storage firewall access, and the
  identity's existing role assignment need verification on the VM later; local
  Compose validation cannot prove them. See [Azure IMDS access](https://learn.microsoft.com/en-us/azure/virtual-machines/instance-metadata-service).
- At the end of that preparation, no HTTPS listener or authentication was deployed.
  Future work must add a host reverse proxy listening on private port 443 with
  upstream `http://127.0.0.1:5000`. Use an internal CA certificate whose SAN
  includes `tracking.mlflow.internal`, protect its private key, and install CA
  trust on AKS and operator clients. Keep the existing private network restrictions.
- Require authentication across the UI, tracking/registry APIs, and artifact
  endpoints. A lightweight option for this demo is proxy HTTP Basic authentication
  over TLS, with a protected password-hash file and separately delivered client
  credentials. MLflow's allowed-host and CORS checks are not user authentication.
  Set trusted proxy forwarding addresses to the actual Docker host gateway after
  checking the proxy topology; preserve the original host and HTTPS scheme.
- After that work, clients can use `MLFLOW_TRACKING_URI` and `MLFLOW_REGISTRY_URI`
  set to `https://tracking.mlflow.internal`, `MLFLOW_TRACKING_SERVER_CERT_PATH`
  pointing to the trusted CA bundle, and securely supplied
  `MLFLOW_TRACKING_USERNAME` / `MLFLOW_TRACKING_PASSWORD` for Basic authentication.
  Keep client `MLFLOW_ENABLE_PROXY_MULTIPART_UPLOAD` and
  `MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD` false (their defaults) so transfers
  continue through the server. No Blob credentials are required on those clients.
  See [MLflow client environment settings](https://mlflow.org/docs/latest/api_reference/python_api/mlflow.environment_variables.html).

### Resource budget and validation limits

PostgreSQL is capped at 0.5 CPU and 384 MiB RAM; MLflow uses one worker, up to
1 CPU and 1 GiB RAM. The combined container memory limit is 1,408 MiB, leaving
roughly 2,688 MiB on the Terraform-defined `Standard_B2als_v2` (2 vCPUs, 4 GiB RAM)
for Ubuntu, Docker, the VM Agent, and a future small proxy. These are configured
limits, not measured usage; the live VM size was not queried. See the
[Microsoft Basv2 size table](https://learn.microsoft.com/en-us/azure/virtual-machines/sizes/general-purpose/basv2-series).
Large artifacts or concurrent requests can exhaust the container limits. Expect
several hundred MiB of idle application memory, but measure after an approved
deployment. Building the full MLflow image can temporarily use more memory than
the runtime budget; it has not been built here. Review any external build or
resource adjustment separately if needed. This burstable VM also depends on CPU
credits during sustained image builds or heavy tracking traffic.

Allow several GiB of OS-disk space for image layers and build cache. Docker logs
are bounded to about 60 MB across the two services. PostgreSQL data and WAL grow
on the existing data disk; model artifacts grow in Blob Storage. No new Azure
resources are requested. Existing VM, disks, outbound networking, and Blob
capacity/transactions continue to be cost drivers. This is a single-VM demo;
backup/restore procedures and high availability remain future operational work.

Local checks run for this preparation (23 focused tests passed):

```bash
.venv/bin/python -m pytest -q tests/test_mlflow_cloud.py
```

The test suite renders Compose using only temporary dummy credentials and checks
private ports/networks, persistence, restart/health settings, artifact proxying,
URL escaping, mounted-disk/version guards, credential preservation, and secret
output suppression. The local Docker Compose parser is version 5.4.0; the VM's
reported version is 5.6.1. The unchanged local configuration is also checked with
`config --quiet`, with its existing secrets kept out of output.

Python 3.10 syntax checks passed for the VM script and tests. The generated
`/tmp/mlflow_cloud_run_command_install.sh` also passed shell/Python syntax checks
and payload checksums; its installer was not executed. This temporary delivery
file can be regenerated with the documented command if the local session ends.

No image build, container start, VM Run Command, Terraform command, Azure resource
change, PostgreSQL data access, retraining, or Blob upload was performed. Runtime
image compatibility, actual memory use, managed identity/Blob access, reboot mount
ordering, and private HTTPS/authentication remain unverified until separately
authorized deployment and validation.

## Private MLflow HTTPS proxy — prepared, not deployed

This phase prepares `compose.mlflow.proxy.yaml`, `nginx.mlflow.conf`,
`scripts/check_mlflow_proxy.py`, and `tests/test_mlflow_proxy.py`; it also updates this README and excludes
`.mlflow-proxy/` from Git and Docker build contexts. Terraform, both MLflow
Dockerfiles, the existing cloud Compose, deployment script, and training manifests
are unchanged. No Azure command or deployment was run in this phase.

The separate Compose project runs only Nginx, using Linux host networking so it
can reach the existing `http://127.0.0.1:5000` publication. Its only listener is
`10.20.0.4:443`. There is no port 80 listener. PostgreSQL stays on its existing
internal network with its existing data disk; MLflow stays on loopback. The proxy
does not mount database credentials, database files, or artifacts. Deploying or
removing this project does not recreate either existing container.

Nginx checks HTTP Basic credentials before forwarding **every path**, including
the UI, health endpoint, tracking/registry APIs, and artifact uploads/downloads.
There is no unauthenticated health exception. Credentials travel only inside TLS;
Nginx removes the Authorization header before forwarding over VM loopback. It
overwrites forwarded host, scheme, and client-address headers. MLflow's existing
allowed-host/CORS settings remain enabled. See [Nginx Basic authentication](https://nginx.org/en/docs/http/ngx_http_auth_basic_module.html).

Use separate operator and Job accounts with random passwords. Both have full
MLflow access: this small demo has **no per-user authorization, experiment
isolation, SSO, or MFA**. Do not grant accounts to untrusted users. Password hashes
are SHA-512-crypt with 100,000 rounds; random 256-bit passwords avoid dependence on
human password strength. TLS permits only 1.2/1.3. Access logs are disabled to
avoid storing sensitive query strings; only critical proxy errors are logged.
Requests are limited per source IP (20/second plus a burst of 40); AKS overlay
traffic may share a node IP. Uploads are limited to 256 MiB each, with 300-second
upstream inactivity timeouts. Uploads/downloads stream rather than filling disk.
The proxy is limited to 0.25 CPU, 128 MiB RAM, and a 16 MiB temporary filesystem.

### Prerequisites and image review

All commands below are **manual review instructions for after approval**. Do not
run the earlier cloud-stack `--deploy` script for this change. No Terraform,
database migration, container restart, or training is needed.

The existing administration route is Azure VM Run Command; there is no approved
SSH or other protected transfer route. The separate Run Command procedure below
requires a new deployment approval and has **not** been executed. This preparation
does not open SSH or create Bastion/VPN resources. Do
not put passwords, private keys, or CA passphrases into Run Command parameters,
terminal recordings, command history, or deployment logs. Public CSRs and
certificates and the two reviewed proxy configuration files are safe to transfer
through the existing nonsecret delivery process. Transfer the password-hash file
only after encrypting it to the VM's temporary transport public key, as described
below. Its private key and the server TLS key are generated and retained on the VM.

The pinned publisher image is **`nginx:1.30.6-alpine3.24-slim`** from
[Docker's official Nginx image](https://hub.docker.com/_/nginx), on Alpine 3.24.3.
The Compose file pins its **linux/amd64 child manifest**, not the multi-platform
index, and explicitly selects `linux/amd64`:

```text
nginx@sha256:8f06fd647c6687eae0fd7bee8a43df66e61edb9f093bb0a9079d69cb355b879b
```

The tag's multi-platform index is
`sha256:dede8895648b461178c3bc604f7eed4423efe5220b2c4d839f5eb3d34ac3f8f7`.
Registry manifest selection and a digest-based pull verified amd64. Running that
exact image verified Nginx **1.30.6**, worker UID/GID **101**, musl **1.2.6-r3**,
and runtime OpenSSL **3.5.9-r0**. Alpine's main repository branch is supported
[through June 2028](https://alpinelinux.org/releases/).

[Nginx's security advisories](https://nginx.org/en/security_advisories.html) and
[1.30.6 release notes](https://nginx.org/en/CHANGES-1.30) list fixes for the October
2026 alias/rewrite overflow, script evaluation overflow, HTTP/3 request injection,
TLS ticket forgery, and AIO use-after-free issues. This configuration also does
not enable HTTP/3, AIO, SSI, dynamic modules, or TLS session tickets. These settings
reduce exposure; they do not substitute for patching.

Trivy **0.76.1**, scanning all 21 installed OS packages in the exported exact
amd64 image, reported **zero known OS-package vulnerabilities**. Its database was
updated at `2026-10-27T19:17:44Z` (2026-10-28 in India). The scanner image was
`aquasec/trivy@sha256:790fd66d1697395d8693d1acaa1ea702406a20f109b6fc7bac8db623eca6c06c`.
This does not certify absence of vulnerabilities or cover the host kernel,
configuration flaws, or every upstream/vendor package. Re-scan before deployment.

The official `1.30.6-trixie` candidate was rejected for this demo: its 145-package
scan returned 1 critical, 59 high, 106 medium, 164 low, and 61 unknown findings
(package/CVE pairs), including critical libxml2 `CVE-2026-6653` and fixable high
libbrotli1 `CVE-2026-111497`. The old 1.28.0 image is also not approved. Reports
and exported images are local only under `/tmp/mlflow-proxy-image-review/`.

Repeat the exact selected image checks on the workstation:

```bash
cd ~/azure-mlops-project
export MLFLOW_PROXY_IMAGE=nginx@sha256:8f06fd647c6687eae0fd7bee8a43df66e61edb9f093bb0a9079d69cb355b879b
docker pull --platform linux/amd64 "$MLFLOW_PROXY_IMAGE"
docker run --rm --pull=never --network none --entrypoint sh "$MLFLOW_PROXY_IMAGE" \
  -c 'nginx -v; id nginx'
MLFLOW_PROXY_TEST_IMAGE="$MLFLOW_PROXY_IMAGE" PYTHONDONTWRITEBYTECODE=1 \
  .venv/bin/python -m pytest -q tests/test_mlflow_cloud.py tests/test_mlflow_proxy.py -p no:cacheprovider
```

Stop if the version, digest, worker identity, or tests do not meet these checks.
The image must also be pulled onto the VM before startup. Pulling/storing one
small image uses existing outbound bandwidth and OS-disk space; it creates no new
Azure resources. Existing VM, disk, NAT, and Blob charges continue.

### Docker networking verification and remaining live checks

The cloud Compose publishes MLflow as `127.0.0.1:5000:5000`; MLflow listens on
`0.0.0.0:5000` inside its container. It joins an internal database bridge and a
separate egress bridge. The proxy uses `network_mode: host`, so on rootful Linux
it shares the VM's network namespace and can use the **host's** loopback publication.
A default bridge-mode proxy would use its own loopback and fail. See
[Docker host networking](https://docs.docker.com/engine/network/drivers/host/).

A new local test started disposable MLflow **3.17.2** with a temporary SQLite
store, two equivalent Docker bridges, and a loopback-only published port. A
process in the **exact pinned Nginx image**, with host networking, reached its
`/health` endpoint successfully; a bridge-mode process could not. The existing
TLS/auth tests additionally exercise the running Nginx proxy with a synthetic
upstream. No persistent database or artifact volume was mounted. These tests
verify Docker behavior locally, not the VM's actual live state.

There were no running containers on this workstation Docker host. Azure guest
access was prohibited for this task, so the VM's running port bindings, Docker
mode, firewall behavior, and container health were **not independently inspected**.
`scripts/check_mlflow_proxy.py --network-only` is a read-only VM preflight for
that gap: it selects only status, health, ports, and networks from Docker, checks
the actual internal database network and loopback publication, and requests host
MLflow health without a proxy. It does not start containers or access Azure APIs.
The full check also validates protected TLS/auth files. Neither check was run on
Azure in this phase. The VM must use the reviewed rootful Linux amd64 topology.

### Private CA, certificate, and credentials

At the original preparation, certificates/passwords had not been generated on
this workstation and `.mlflow-proxy/` was absent. Local material has since been
prepared; see "Local HTTPS certificate and account preparation (2026-10-28)"
below. The following original procedure generates the server key on the VM.

Use OpenSSL 3 and Python 3 on the workstation and VM. The CA is valid for 30 days;
the server certificate is valid for 14 days for the 10-day demo. Generate them
near deployment time. The CA private key is encrypted and remains offline on the
operator workstation; never copy it to the VM, AKS, or a container image. Protect
its passphrase in a password manager. These are new proxy credentials; never
reuse or edit `/etc/mlflow/mlflow.env` or its database password.

On the workstation (the directory must not already exist):

```bash
cd ~/azure-mlops-project
umask 077
mkdir -m 700 .mlflow-proxy
cd .mlflow-proxy
openssl req -x509 -newkey rsa:3072 -sha256 -days 30 \
  -keyout ca.key -out ca.crt -subj '/CN=Azure MLOps demo private CA' \
  -addext 'basicConstraints=critical,CA:TRUE,pathlen:0' \
  -addext 'keyUsage=critical,keyCertSign,cRLSign'
# OpenSSL prompts for the CA encryption passphrase; do not pass it in arguments.
cat > server.ext <<'EOF'
basicConstraints=critical,CA:FALSE
keyUsage=critical,digitalSignature,keyEncipherment
extendedKeyUsage=serverAuth
subjectAltName=DNS:tracking.mlflow.internal
EOF
python3 - <<'PY'
from pathlib import Path
import secrets
import subprocess

with Path('users.htpasswd').open('x') as hashes:
    for account in ('operator', 'training_job'):
        password = secrets.token_urlsafe(32)
        with Path(account + '.username').open('x') as output:
            output.write(account)
        with Path(account + '.password').open('x') as output:
            output.write(password)
        salt = 'rounds=100000$' + secrets.token_hex(8)
        result = subprocess.run(['openssl', 'passwd', '-6', '-salt', salt, '-stdin'],
                                input=password + '\n', text=True,
                                capture_output=True, check=True)
        hashes.write(account + ':' + result.stdout.strip() + '\n')
print('Created protected account files; passwords were not printed.')
PY
```

On the VM, generate only the server key and public CSR. Refuse existing proxy
files to avoid accidentally replacing an active certificate or credentials:

```bash
sudo install -d -o root -g 101 -m 0750 /etc/mlflow/proxy
sudo sh -eu <<'SH'
umask 077
cd /etc/mlflow/proxy
test ! -e server.key
test ! -e server.csr
test ! -e server.crt
test ! -e users.htpasswd
openssl req -new -newkey rsa:3072 -noenc -sha256 \
  -keyout server.key -out server.csr -subj '/CN=tracking.mlflow.internal'
chmod 0600 server.key
SH
```

Transfer only `server.csr` to workstation `.mlflow-proxy/`, then sign offline:

```bash
cd ~/azure-mlops-project/.mlflow-proxy
openssl x509 -req -in server.csr -CA ca.crt -CAkey ca.key -CAcreateserial \
  -out server.crt -days 14 -sha256 -extfile server.ext
openssl verify -CAfile ca.crt -purpose sslserver \
  -verify_hostname tracking.mlflow.internal server.crt
openssl x509 -in server.crt -checkend 864000 -noout
```

The last command checks that more than 10 days remain. Transfer `server.crt`,
`ca.crt`, and `users.htpasswd` to a protected VM staging directory, referenced
below by `PROXY_STAGING_DIRECTORY`. Transfer `compose.mlflow.proxy.yaml` and
`nginx.mlflow.conf` to `/opt/mlflow` using the reviewed nonsecret delivery process.
Do not transfer the CA key or plaintext password files to the VM. Verify the
CA certificate fingerprint through a separate trusted channel before installing
trust (`openssl x509 -in ca.crt -noout -fingerprint -sha256`).

### Separate Run Command procedure — only after explicit deployment approval

This is documentation only: **none of these Azure commands was executed**.
Run Command is the user's existing administration route. It runs as root through
the VM Agent and returns limited output; inspect the guest exit status as well as
the Azure operation status. Serialize these steps. See [Azure's Run Command
restrictions](https://learn.microsoft.com/en-us/azure/virtual-machines/linux/run-command).
No SSH, public IP, NSG changes, storage resources, or new Azure services are needed.

First stage only the three reviewed **nonsecret** files. Reuse the earlier
"Exact future deployment commands" SHA-256/base64 delivery generator with this
exact whitelist and destination (all other installer checks remain the same):

```python
names = ["compose.mlflow.proxy.yaml", "nginx.mlflow.conf", "scripts/check_mlflow_proxy.py"]
destination = Path("/tmp/mlflow_proxy_reviewed_files.sh")
```

Review that generated script, then the separately approved commands are:

```bash
az vm run-command invoke --resource-group rg-azure-mlops --name vm-mlflow \
  --command-id RunShellScript --scripts @/tmp/mlflow_proxy_reviewed_files.sh
az vm run-command invoke --resource-group rg-azure-mlops --name vm-mlflow \
  --command-id RunShellScript \
  --scripts 'set -eu; python3 /opt/mlflow/scripts/check_mlflow_proxy.py --network-only'
```

Stop on any preflight failure. Do not run the old cloud deployment script. The
proxy Compose contains only `proxy`, has no dependencies on the cloud project,
and cannot recreate MLflow/PostgreSQL when invoked alone. Never merge the cloud
and proxy Compose files or use `--remove-orphans` across projects.

Next, prepare this **nonsecret** VM bootstrap script locally. It creates new
protected key files but starts no services. Guards refuse replacing existing keys:

```bash
cat > /tmp/mlflow_proxy_bootstrap.sh <<'SH'
#!/bin/sh
set -eu
umask 077
python3 /opt/mlflow/scripts/check_mlflow_proxy.py --network-only
install -d -o root -g 101 -m 0750 /etc/mlflow/proxy
install -d -o root -g root -m 0700 /etc/mlflow/proxy-transfer
test ! -e /etc/mlflow/proxy/server.key
test ! -e /etc/mlflow/proxy/server.csr
test ! -e /etc/mlflow/proxy-transfer/transport.key
openssl req -new -newkey rsa:3072 -noenc -sha256 \
  -keyout /etc/mlflow/proxy/server.key -out /etc/mlflow/proxy/server.csr \
  -subj '/CN=tracking.mlflow.internal' 2>/dev/null
openssl genpkey -algorithm RSA -pkeyopt rsa_keygen_bits:3072 \
  -out /etc/mlflow/proxy-transfer/transport.key 2>/dev/null
openssl pkey -in /etc/mlflow/proxy-transfer/transport.key -pubout \
  -out /etc/mlflow/proxy-transfer/transport.pub
chmod 0600 /etc/mlflow/proxy/server.key /etc/mlflow/proxy-transfer/transport.key
cat /etc/mlflow/proxy-transfer/transport.pub
cat /etc/mlflow/proxy/server.csr
SH
chmod 0600 /tmp/mlflow_proxy_bootstrap.sh
# Future VM mutation: review and obtain deployment approval first.
az vm run-command invoke --resource-group rg-azure-mlops --name vm-mlflow \
  --command-id RunShellScript --scripts @/tmp/mlflow_proxy_bootstrap.sh
```

Save only the returned public-key PEM block as `.mlflow-proxy/transport.pub` and
the public CSR PEM block as `.mlflow-proxy/server.csr`. A partial/truncated result
is a failure; retrieve each public file separately if necessary. Verify the
transport public-key fingerprint against the same root-owned VM file using a
separate authenticated Run Command read before encryption:

```bash
openssl pkey -pubin -in .mlflow-proxy/transport.pub -outform DER | openssl dgst -sha256
az vm run-command invoke --resource-group rg-azure-mlops --name vm-mlflow \
  --command-id RunShellScript \
  --scripts 'set -eu; openssl pkey -pubin -in /etc/mlflow/proxy-transfer/transport.pub -outform DER | openssl dgst -sha256'
```

Generate the offline CA/accounts using the workstation commands above and sign
the CSR there. If the directory already contains the returned public files,
skip only its `mkdir` command, confirm it is a real directory owned by you, set
its mode to 0700, and keep `umask 077`; never overwrite an existing CA or accounts.
Encrypt the **two-account hash file**, not plaintext passwords:

```bash
cd ~/azure-mlops-project
test "$(wc -c < .mlflow-proxy/users.htpasswd)" -le 318
openssl pkeyutl -encrypt -pubin -inkey .mlflow-proxy/transport.pub \
  -in .mlflow-proxy/users.htpasswd -out .mlflow-proxy/users.htpasswd.oaep \
  -pkeyopt rsa_padding_mode:oaep -pkeyopt rsa_oaep_md:sha256 -pkeyopt rsa_mgf1_md:sha256
```

RSA-3072 OAEP SHA-256 supports at most 318 plaintext bytes. This is enough for
the two generated entries; stop if it exceeds that size. Do not split the file
into raw RSA blocks or fall back to unencrypted transport. A local test verifies
round-trip recovery and rejection of modified ciphertext. See [OpenSSL OAEP
options](https://docs.openssl.org/3.5/man1/openssl-pkeyutl/).

The following workstation command packages **only public certificates and
ciphertext** into a second delivery script. No plaintext password, password hash,
CA private key, or server/transport private key enters the Azure payload:

```bash
python3 - <<'PY'
import base64
import hashlib
from pathlib import Path

names = ('ca.crt', 'server.crt', 'users.htpasswd.oaep')
payload = {}
for name in names:
    content = (Path('.mlflow-proxy') / name).read_bytes()
    payload[name] = (hashlib.sha256(content).hexdigest(), base64.b64encode(content).decode('ascii'))
installer = '''import base64
import hashlib
import os
from pathlib import Path
import stat

payload = PAYLOAD_LITERAL
root = Path('/etc/mlflow/proxy-transfer')
status = root.lstat()
if (os.geteuid() != 0 or not stat.S_ISDIR(status.st_mode) or status.st_uid != 0
        or stat.S_IMODE(status.st_mode) != 0o700):
    raise SystemExit('Unsafe transfer directory')
decoded = {name: base64.b64decode(value[1], validate=True) for name, value in payload.items()}
for name, content in decoded.items():
    if hashlib.sha256(content).hexdigest() != payload[name][0]:
        raise SystemExit('Transfer checksum mismatch')
for name, content in decoded.items():
    descriptor = os.open(root / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, 'wb') as output:
        output.write(content)
print('Public certificates and encrypted hash file staged; no services started')
'''.replace('PAYLOAD_LITERAL', repr(payload))
path = Path('/tmp/mlflow_proxy_encrypted_files.sh')
path.write_text("#!/bin/sh\nset -eu\numask 077\npython3 - <<'PY_DELIVERY'\n" + installer + '\nPY_DELIVERY\n')
path.chmod(0o600)
print('Prepared', path)
PY
# Future VM mutation: run only after separate deployment approval.
az vm run-command invoke --resource-group rg-azure-mlops --name vm-mlflow \
  --command-id RunShellScript --scripts @/tmp/mlflow_proxy_encrypted_files.sh
```

Finally, prepare this root-only installation script locally; the command below
is also a future action requiring approval. It decrypts on the VM without
printing hashes, validates all protected files, pulls the pinned image, checks
Nginx syntax, and starts **only** the proxy. It never reads the database password:

```bash
cat > /tmp/mlflow_proxy_activate.sh <<'SH'
#!/bin/sh
set -eu
umask 077
python3 /opt/mlflow/scripts/check_mlflow_proxy.py --network-only
test ! -e /etc/mlflow/proxy/users.htpasswd
test ! -e /etc/mlflow/proxy/server.crt
test ! -e /etc/mlflow/proxy/ca.crt
openssl pkeyutl -decrypt -inkey /etc/mlflow/proxy-transfer/transport.key \
  -in /etc/mlflow/proxy-transfer/users.htpasswd.oaep \
  -out /etc/mlflow/proxy-transfer/users.htpasswd \
  -pkeyopt rsa_padding_mode:oaep -pkeyopt rsa_oaep_md:sha256 -pkeyopt rsa_mgf1_md:sha256
install -o root -g 101 -m 0640 /etc/mlflow/proxy-transfer/users.htpasswd /etc/mlflow/proxy/users.htpasswd
install -o root -g root -m 0644 /etc/mlflow/proxy-transfer/server.crt /etc/mlflow/proxy/server.crt
install -o root -g root -m 0644 /etc/mlflow/proxy-transfer/ca.crt /etc/mlflow/proxy/ca.crt
python3 /opt/mlflow/scripts/check_mlflow_proxy.py
docker pull --platform linux/amd64 nginx@sha256:8f06fd647c6687eae0fd7bee8a43df66e61edb9f093bb0a9079d69cb355b879b
# 443 must be free before starting; inspect this output and stop on a conflict.
if ss -H -lnt 'sport = :443' | read -r occupied; then
  echo 'Port 443 is occupied; stopped without starting proxy' >&2
  exit 1
fi
docker compose --env-file /dev/null -f /opt/mlflow/compose.mlflow.proxy.yaml config --quiet
docker compose --env-file /dev/null -f /opt/mlflow/compose.mlflow.proxy.yaml run --rm --no-deps --pull never proxy -t
docker compose --env-file /dev/null -f /opt/mlflow/compose.mlflow.proxy.yaml up -d --no-deps --no-build --pull never proxy
# Remove only the new temporary transport material after successful startup.
rm /etc/mlflow/proxy-transfer/users.htpasswd /etc/mlflow/proxy-transfer/transport.key
SH
chmod 0600 /tmp/mlflow_proxy_activate.sh
az vm run-command invoke --resource-group rg-azure-mlops --name vm-mlflow \
  --command-id RunShellScript --scripts @/tmp/mlflow_proxy_activate.sh
```

Do not add `set -x`, print files, or inspect whole container environments. Failures
leave staged material root-only for diagnosis; do not blindly rerun bootstrap or
overwrite keys. SHA-256 detects transfer errors, while authenticated Azure access
and encryption protect delivery; anyone with root/Run Command/Docker control can
still access VM secrets. On success, perform the HTTPS/auth checks below through
an authorized private path before approving AKS changes or training. Deployment
remains blocked until this separate procedure is explicitly approved and the VM
preflight, production certificate signing, and encrypted delivery are completed.

### Equivalent VM deployment commands, after approval

Run inside an approved VM session. Set the two nonsecret environment variables
to the actual protected staging directory and the digest that passed local tests.
The checks do not contact Azure's control plane. Do not print a full live Compose
configuration or inspect existing container environments.

```bash
export PROXY_STAGING_DIRECTORY=/path/to/protected/proxy-staging
export MLFLOW_PROXY_IMAGE=nginx@sha256:8f06fd647c6687eae0fd7bee8a43df66e61edb9f093bb0a9079d69cb355b879b
sudo install -o root -g 101 -m 0640 "$PROXY_STAGING_DIRECTORY/users.htpasswd" /etc/mlflow/proxy/users.htpasswd
sudo install -o root -g root -m 0644 "$PROXY_STAGING_DIRECTORY/server.crt" /etc/mlflow/proxy/server.crt
sudo install -o root -g root -m 0644 "$PROXY_STAGING_DIRECTORY/ca.crt" /etc/mlflow/proxy/ca.crt
sudo openssl verify -CAfile /etc/mlflow/proxy/ca.crt -purpose sslserver \
  -verify_hostname tracking.mlflow.internal /etc/mlflow/proxy/server.crt
sudo openssl x509 -in /etc/mlflow/proxy/server.crt -checkend 864000 -noout
sudo python3 /opt/mlflow/scripts/check_mlflow_proxy.py
sudo docker pull --platform linux/amd64 "$MLFLOW_PROXY_IMAGE"
curl --fail --silent --show-error http://127.0.0.1:5000/health
sudo ss -lnt '( sport = :443 or sport = :5000 or sport = :5432 )'
# Stop if 443 is occupied, 5000 is not loopback-only, or 5432 is published.
sudo docker compose --env-file /dev/null \
  -f /opt/mlflow/compose.mlflow.proxy.yaml config --quiet
sudo docker compose --env-file /dev/null \
  -f /opt/mlflow/compose.mlflow.proxy.yaml run --rm --no-deps --pull never proxy -t
# nginx -t checks configuration and key/certificate compatibility, without listening.
sudo docker compose --env-file /dev/null \
  -f /opt/mlflow/compose.mlflow.proxy.yaml up -d --no-deps --no-build --pull never proxy
```

Nginx's root master reads the root-only server key, binds 443, and runs workers as
UID/GID 101. Workers can read the root:101 password-hash file. Capabilities are
limited to binding the port, changing worker identity, and owning temporary
directories. There is no Docker socket mount. Host networking gives the proxy
host-level network reach, so keep the image and VM administrators trusted.

### Verification, UI access, and AKS trust

On the VM, these requests validate the CA and DNS SAN even when DNS is overridden
locally. The first must return **401**, never 200; the second prompts for the
operator password and must succeed. Retrieve the operator password privately
from its protected workstation file/password manager, never from a command argument.

```bash
curl --silent --show-error --cacert /etc/mlflow/proxy/ca.crt \
  --resolve tracking.mlflow.internal:443:10.20.0.4 \
  -o /dev/null -w '%{http_code}\n' https://tracking.mlflow.internal/health
curl --fail --silent --show-error --cacert /etc/mlflow/proxy/ca.crt \
  --resolve tracking.mlflow.internal:443:10.20.0.4 \
  --user operator https://tracking.mlflow.internal/health
```

For UI access, import only `ca.crt` into the operator browser/OS trust store,
verify its fingerprint, and browse to `https://tracking.mlflow.internal` through
an already authorized private network path that can resolve the name and reach
443. The current NSG permits AKS node sources; an ordinary laptop will not have
access. Do not open a public listener or broaden the NSG for this preparation.
The browser presents a Basic login dialog. Remove the demo CA from trust after
the demo; Basic credentials may remain cached until the browser session closes.

AKS training Jobs will mount the **public CA only**, use a separate Kubernetes
Secret for their Basic credentials, and leave certificate/hostname verification
enabled. `k8s/train-ray-aks-job.yaml` now enables `--mlflow` and contains the
tracking URI, CA path, Secret references, and read-only CA mount. The existing
Ray connection, Blob configuration, workload identity, resources, and output
mount remain unchanged; no training Python code changes are needed.

Before launching training, create these two objects in the driver's namespace
(`default` for the existing Ray cluster), using the existing protected files.
These commands are for a separately approved deployment; they were not executed:

```bash
cd ~/azure-mlops-project
set -euo pipefail
set +x
export TRAINING_NAMESPACE=default
test -r .mlflow-proxy/ca.crt
test -s .mlflow-proxy/training_job.username
test -s .mlflow-proxy/training_job.password
kubectl --context aks-azure-mlops create configmap mlflow-private-ca \
  --namespace "$TRAINING_NAMESPACE" \
  --from-file=ca.crt=.mlflow-proxy/ca.crt
kubectl --context aks-azure-mlops create secret generic mlflow-proxy-auth \
  --namespace "$TRAINING_NAMESPACE" \
  --from-file=username=.mlflow-proxy/training_job.username \
  --from-file=password=.mlflow-proxy/training_job.password
```

`--from-file` reads credentials directly from protected files; the commands print
only resource creation confirmations. Do not use `cat`, `--from-literal`, verbose
request logging, or Secret output with `-o yaml` / `-o json`. Keep tracing disabled.
The existing credential files contain single-line values without trailing
newlines; preserve their exact bytes. `create` refuses to overwrite an existing
object. If either object already exists, inspect its metadata/references and
confirm it is the intended object before proceeding; do not delete or overwrite it.

The following reference example also includes registry and multipart settings
from the proxy plan. The current Job adds only the four required tracking
environment variables; registry and multipart changes are not part of this update:

```yaml
env:
  - name: MLFLOW_TRACKING_URI
    value: https://tracking.mlflow.internal
  - name: MLFLOW_REGISTRY_URI
    value: https://tracking.mlflow.internal
  - name: MLFLOW_TRACKING_SERVER_CERT_PATH
    value: /etc/mlflow-ca/ca.crt
  - name: MLFLOW_TRACKING_USERNAME
    valueFrom:
      secretKeyRef: {name: mlflow-proxy-auth, key: username}
  - name: MLFLOW_TRACKING_PASSWORD
    valueFrom:
      secretKeyRef: {name: mlflow-proxy-auth, key: password}
  - name: MLFLOW_ENABLE_PROXY_MULTIPART_UPLOAD
    value: "false"
  - name: MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD
    value: "false"
volumeMounts:
  - name: mlflow-private-ca
    mountPath: /etc/mlflow-ca
    readOnly: true
# Add under the Pod's volumes:
volumes:
  - name: mlflow-private-ca
    configMap:
      name: mlflow-private-ca
```

Keep `MLFLOW_TRACKING_INSECURE_TLS` unset. Do not put credentials in a URL, image,
ConfigMap, manifest literal, or Ray worker environment unnecessarily. MLflow
supports these [client credentials and CA settings](https://mlflow.org/docs/latest/tracking/server/#authentication-and-encryption).
Restrict Secret read/list and Pod exec/create permissions in this namespace;
Kubernetes Secrets are base64-encoded, not automatically a secret vault. Confirm
cluster secret-at-rest protections before wider use. If the Pod uses an HTTP
proxy, extend its existing `NO_PROXY` with the internal DNS name.

Use `mlflow-artifacts:/...` experiments so artifacts use this same authenticated
endpoint. Older experiments with direct Blob/local artifact locations are not
migrated by this proxy; preserve them and create a new proxied experiment later
if needed. Client Blob credentials are not required for proxied MLflow artifacts;
the VM's existing managed identity continues to handle Blob access. Training may
still need its existing workload identity for unrelated input/output storage.

After a separately approved deployment, verify Pod DNS, trusted TLS, wrong/missing
credentials returning 401 on UI/API/artifact paths, and an authenticated MLflow
artifact upload/download with matching hashes before any training. Verify registry
operations and UI redirects too; the existing server's handling of forwarded
headers has not been checked live. Do not disable its security middleware to fix
a redirect issue. Local tests cannot establish AKS routing or Azure Blob access.

### Rollback and local test results

Rollback from an approved VM session stops and removes **only** the proxy:

```bash
sudo docker compose --env-file /dev/null \
  -f /opt/mlflow/compose.mlflow.proxy.yaml stop proxy
sudo docker compose --env-file /dev/null \
  -f /opt/mlflow/compose.mlflow.proxy.yaml rm -f proxy
```

MLflow remains reachable only on VM loopback. PostgreSQL data, metadata, Blob
artifacts, all existing volumes, and database credentials remain in place. Do not
run `down -v`, remove data directories, or redeploy the cloud stack. Retain protected
proxy files for diagnosis. For a later proxy-only update, securely back up its
configuration/certificates/hash file and digest first; restore those and recreate
only the proxy to revert it. Replacing a mounted configuration file by rename
requires recreating the proxy so its bind mount sees the new file.

For account rotation, generate a new random password and hash, securely replace
the corresponding entry, update the Job Secret, and recreate only the proxy.
Already running Jobs keep old environment values; coordinate rotation with their
completion. Issue a fresh certificate before expiry and recreate only the proxy.
At demo cleanup, remove client CA trust and the two demo Kubernetes objects only
after confirming they are no longer needed; protect/delete the offline CA key and
password files according to your retention policy.

Local validation uses temporary synthetic CA/server keys and dummy passwords,
an isolated loopback upstream, and a uniquely named disposable Nginx container
that the tests remove. It never mounts existing data or reaches Azure. The regular
tests need Python, pytest, PyYAML, OpenSSL, and Docker Compose's offline parser:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q \
  tests/test_mlflow_cloud.py tests/test_mlflow_proxy.py -p no:cacheprovider
```

Set `MLFLOW_PROXY_TEST_IMAGE` to a locally pulled digest to also run the runtime
checks (Docker daemon access required; no image is pulled by the tests). These
check UI/API/artifact authentication, correct/wrong CA and hostname handling,
artifact byte integrity, MLflow SDK credential/CA configuration, forwarded-header
sanitization, wrong Host rejection, plaintext HTTP rejection, and upload limits.
The test server is a synthetic upstream, not the production MLflow/Blob stack.
Only listener addresses and upstream ports differ from the production Nginx
configuration; the tests use temporary readable fixture keys, while deployment
requires root-only key permissions.

The current validation image is the pinned Nginx 1.30.6 Alpine slim amd64
manifest documented above. Runtime tests reject an image that differs from Compose.
The previous 42-test result against Nginx 1.28.0 is historical and does not authorize
using that older image.

During the earlier preparation on 2026-10-28, **42 focused tests passed** (23 existing cloud-stack tests and
19 proxy tests), including the local runtime checks. All nine new README shell
blocks and embedded Python passed syntax checks without execution. Python 3.10
syntax and new-file whitespace checks passed. Disposable proxy containers were
removed; existing containers were not restarted. No production certificates or
credentials were generated, and no Azure, Terraform, or training action was run.

The current digest review on 2026-10-28 passed **50 focused tests** (23 cloud-stack
and 27 proxy/preflight/transport tests), using the exact pinned Alpine amd64 image.
This includes authenticated MLflow SDK artifact upload, all prior TLS/auth checks,
real disposable MLflow Docker networking, rejection of unsafe VM port/network
metadata, and encrypted-hash round-trip/tamper tests. All 15 proxy README shell
blocks, embedded Python, and nested bootstrap/installer scripts passed syntax
checks without execution; Python 3.10 syntax and whitespace checks passed.
Production CA/accounts, live VM preflight, encrypted file delivery, and deployment
remain pending. No Azure action or existing-service restart occurred.

## MLflow Host header 403 fix (2026-10-28)

The failing client uses `http://127.0.0.1:5000`, so its experiment lookup sends
`Host: 127.0.0.1:5000`. The previous cloud startup command allowed only
`tracking.mlflow.internal,localhost,127.0.0.1`. MLflow 3.17.2 matches the entire
Host header, including an explicit port: `127.0.0.1` does not match
`127.0.0.1:5000`. An explicit allowlist replaces MLflow's permissive localhost
defaults. This explains why `/health` can succeed while the experiment API fails:
MLflow exempts `/health` and `/version` from Host validation.

`compose.mlflow.cloud.yaml` now passes `MLFLOW_SERVER_ALLOWED_HOSTS` into the
container, with this narrow default:

```text
tracking.mlflow.internal,localhost,localhost:5000,127.0.0.1,127.0.0.1:5000
```

The old `--allowed-hosts` literal was removed so it cannot override the environment
variable. An optional value in `/etc/mlflow/mlflow.env` overrides this default;
keep any override restricted to trusted hostnames and their exact required ports,
including `127.0.0.1:5000`. No environment-file change is required when the variable
is absent. Do not include schemes, URL paths, or unrestricted wildcard entries.
See [MLflow's allowed-host configuration](https://mlflow.org/docs/latest/self-hosting/security/network/).

The existing Nginx configuration forwards `Host: tracking.mlflow.internal`
without a port, even though its upstream connection uses port 5000. That hostname
remains allowed. No proxy, CORS, Dockerfile, local Compose, database credential,
managed identity, Blob destination, persistence, networking, or Terraform change
is needed. Security middleware stays enabled. The VM runtime configuration was
not inspected remotely; these findings use the project files, installed MLflow
3.17.2 source, and the client URL confirmed by the user.

### Prepare and review the targeted update

Local validation uses dummy credentials and Docker Compose's offline parser:

```bash
PYTHONDONTWRITEBYTECODE=1 MLFLOW_DISABLE_TELEMETRY=true MLFLOW_DISABLE_AGENT_HINT=1 \
  .venv/bin/python -m pytest tests/test_mlflow_cloud.py tests/test_mlflow_proxy.py \
  -q -p no:cacheprovider
```

The tests check the rendered allowlist, environment overrides, unchanged storage
and network configuration, and MLflow's real FastAPI security middleware on the
experiment lookup path. Trusted hosts pass; other hosts, a lookalike domain, a
different loopback port, and the unapproved private-IP URL still receive 403.
Requests run in memory against a synthetic endpoint, without containers, Azure,
or database changes. Optional Docker runtime proxy tests skip unless explicitly
enabled. These tests do not establish the live VM's status or Blob access.

Run the following **locally** to prepare a reviewable VM script. This only creates
`/tmp/mlflow_allowed_hosts_apply.sh`; it does not contact Azure or restart anything.
The eventual update refuses configuration drift outside this exact allowlist
change, validates the candidate with the existing protected environment file,
and backs up the deployed Compose file before replacing it.

```bash
python3 - <<'PY_PREPARE'
import base64
from pathlib import Path

content = Path('compose.mlflow.cloud.yaml').read_bytes()
encoded = base64.b64encode(content).decode('ascii')
script = '''#!/bin/sh
set -eu
umask 077
python3 /opt/mlflow/scripts/deploy_mlflow_vm.py --check
python3 - <<'PY_UPDATE'
import base64
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

root = Path('/opt/mlflow')
current = root / 'compose.mlflow.cloud.yaml'
candidate = root / 'compose.mlflow.cloud.reviewed.yaml'
if current.is_symlink() or candidate.exists() or candidate.is_symlink():
    raise SystemExit('Inspect the deployed file or existing candidate before proceeding')
candidate.write_bytes(base64.b64decode('PAYLOAD_LITERAL', validate=True))
candidate.chmod(0o640)
docker_environment = {'PATH': os.defpath, 'DOCKER_CONFIG': '/root/.docker'}
compose = ['docker', '--host', 'unix:///var/run/docker.sock', 'compose',
           '--project-directory', str(root), '--project-name', 'azure_mlops_mlflow_cloud',
           '--env-file', '/etc/mlflow/mlflow.env']

def render(path):
    result = subprocess.run(compose + ['-f', str(path), 'config', '--format', 'json'],
                            env=docker_environment, capture_output=True, text=True)
    if result.returncode:
        raise SystemExit('Compose validation failed; output suppressed to protect credentials')
    return json.loads(result.stdout)

def without_allowlist(configuration):
    configuration = copy.deepcopy(configuration)
    server = configuration['services']['mlflow']
    server['environment'].pop('MLFLOW_SERVER_ALLOWED_HOSTS', None)
    old_option = '    "--allowed-hosts", "tracking.mlflow.internal,localhost,127.0.0.1",\\n'
    server['command'][-1] = server['command'][-1].replace(old_option, '')
    return configuration

try:
    previous, updated = render(current), render(candidate)
    if without_allowlist(previous) != without_allowlist(updated):
        raise SystemExit('Deployed configuration differs beyond this fix; inspect before applying')
    environment = updated['services']['mlflow']['environment']
    allowed_hosts = environment['MLFLOW_SERVER_ALLOWED_HOSTS'].split(',')
    if '127.0.0.1:5000' not in allowed_hosts or any('*' in host for host in allowed_hosts):
        raise SystemExit('Correct the protected allowed-host override before applying')
    if environment.get('MLFLOW_SERVER_DISABLE_SECURITY_MIDDLEWARE', 'false') != 'false':
        raise SystemExit('Security middleware must remain enabled')
    backup = Path(tempfile.mkdtemp(prefix='allowed-hosts-backup-', dir=root))
    shutil.copy2(current, backup / current.name)
    candidate.replace(current)
    print('Compose validated; previous configuration saved in', backup)
finally:
    candidate.unlink(missing_ok=True)
PY_UPDATE
env -i PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \\
  DOCKER_CONFIG=/root/.docker \\
  docker --host unix:///var/run/docker.sock compose \\
  --project-directory /opt/mlflow --project-name azure_mlops_mlflow_cloud \\
  --env-file /etc/mlflow/mlflow.env -f /opt/mlflow/compose.mlflow.cloud.yaml \\
  up --detach --no-deps --no-build --pull never --force-recreate \\
  --wait --wait-timeout 240 mlflow
curl --noproxy '*' --fail --silent --show-error --max-time 10 --get \\
  --data-urlencode experiment_name=Default \\
  http://127.0.0.1:5000/api/2.0/mlflow/experiments/get-by-name
printf '\\n'
status=$(curl --noproxy '*' --silent --show-error --max-time 10 \\
  -H 'Host: attacker.example:5000' -o /dev/null -w '%{http_code}' \\
  'http://127.0.0.1:5000/api/2.0/mlflow/experiments/get-by-name?experiment_name=Default')
test "$status" = 403
printf 'Untrusted Host rejected: HTTP %s\\n' "$status"
'''.replace('PAYLOAD_LITERAL', encoded)
destination = Path('/tmp/mlflow_allowed_hosts_apply.sh')
destination.write_text(script)
destination.chmod(0o600)
print('Prepared', destination, '; review before running')
PY_PREPARE
bash -n /tmp/mlflow_allowed_hosts_apply.sh
```

After reviewing the script, the following is the **future apply command**. It was
not executed during preparation. It recreates only MLflow using the existing
image; PostgreSQL and the separate proxy are not restarted. There is a brief
MLflow interruption, so run it when no client jobs are writing. It does not pull
images, rebuild, rotate credentials, initialize a database, or run Terraform.

```bash
az vm run-command invoke \
  --resource-group rg-azure-mlops --name vm-mlflow \
  --command-id RunShellScript --scripts @/tmp/mlflow_allowed_hosts_apply.sh
```

Check both the Azure result and guest script exit status. The script verifies the
actual experiment API, expecting HTTP 200 and JSON for the existing `Default`
experiment, then checks that an untrusted Host still returns 403. The checks only
read metadata. Do not use `set_experiment` for verification because it can create
an experiment. If `Default` was renamed, use a known existing experiment name.
A healthy `/health` response alone cannot validate this fix.

For a separate read-only Python check from the same VM/client environment that
experienced the error (with MLflow installed), run:

```bash
python3 - <<'PY'
from mlflow import MlflowClient
client = MlflowClient(tracking_uri='http://127.0.0.1:5000')
experiment = client.get_experiment_by_name('Default')
assert experiment is not None, 'Use the name of an existing experiment'
print('Experiment lookup succeeded; experiment ID:', experiment.experiment_id)
PY
```

Keep the backup directory. To roll back, restore its Compose file to
`/opt/mlflow/compose.mlflow.cloud.yaml`, validate with the same environment file,
and repeat the MLflow-only `up` command above. Do not run the bootstrap `--deploy`
path, `down`, `down -v`, volume removal, or database/artifact cleanup for this fix.

Preparation results: **43 passed, 17 skipped**; the skips are opt-in Docker proxy
runtime checks. One existing SQLAlchemy deprecation warning remains. All four new
shell blocks, the generated apply script, and embedded Python passed syntax
checks. Five offline apply-script dry runs passed: normal update, already-updated
configuration, rejection of unrelated configuration drift, rejection of an
unrestricted override, and rejection of an override missing the client's port.
Successful dry runs preserved the original Compose backup and environment file;
rejected dry runs left the current Compose file unchanged. No Azure operation,
container start/restart, live API request, or data/artifact change was performed.

## Live cloud tracking verification (2026-10-28)

This verification uses the existing `rg-azure-mlops` / `vm-mlflow` deployment.
Read-only Azure Run Command checks confirmed both Compose services were healthy,
MLflow was published only at `127.0.0.1:5000`, and PostgreSQL had no published port.
Its data remains bound to `/mnt/postgres-data/postgresql`. The checker executes
inside the already-running MLflow container through `docker compose exec -T`,
using `http://127.0.0.1:5000`. This exercises the Python client over HTTP without
opening ports, creating containers, or requiring a new client installation.

The prior local integration test also registers a model and updates its
`candidate` alias. This phase instead adds `scripts/verify_mlflow_tracking.py`:
it creates only a uniquely named validation experiment/run, logs two sample
parameters, two metrics, and one 60-byte JSON artifact, then checks their storage.
It reads database credentials and the artifact destination from the existing
container environment. Database checks use a read-only PostgreSQL connection;
Blob verification uses the VM's managed identity, without keys or connection
strings. SDK diagnostics are suppressed so credential-bearing exception messages
cannot reach terminal output. Failures report only their stage and exception type.

The successful creation check produced:

| Item | Result |
| --- | --- |
| Experiment | `tracking_validation_20261027T210106Z_0f1f56eea113` (timestamp is UTC) |
| Experiment ID | `1` |
| Run ID | `5e267afd26b243549c3addbfb7b29635` |
| Run state | `FINISHED`, active |
| Parameters | `sample_count=3`, `test_type=tracking_smoke_test` |
| Metrics | `accuracy=0.9`, `loss=0.1`, both at step 0 |
| PostgreSQL | Matching rows in `experiments`, `runs`, `params`, and `metrics` |
| Artifact | `validation/sample.json`, 60 bytes |
| Storage | Account `mlopsstoragegaurav2026`, container `models` |
| Blob path | `mlflow/1/5e267afd26b243549c3addbfb7b29635/artifacts/validation/sample.json` |
| SHA-256 | `45d2c8d513da648c3c774bfd0b4691a0aec67e70e41dbe428aa67679e077b8d5` |

The artifact was uploaded through MLflow, listed and downloaded through MLflow,
and independently read from that exact Blob path using managed identity. Its
bytes matched at every step. The direct database checks matched the API's
experiment, run status, artifact location, parameters, and metric values.

The checker supports `--run-id 5e267afd26b243549c3addbfb7b29635` to recheck this
record without writing data or creating another experiment. The prepared
workstation payload `/tmp/mlflow_tracking_recheck.sh` embeds the checker and feeds
it to the existing container over standard input; it installs no VM project file.
While that temporary payload exists, repeat the read-only check with:

```bash
az vm run-command invoke \
  --resource-group rg-azure-mlops --name vm-mlflow \
  --command-id RunShellScript --scripts @/tmp/mlflow_tracking_recheck.sh \
  --output json --only-show-errors
```

Check the report's `status` and checks as well as the Azure operation result:
an Azure Run Command success alone does not prove that the guest test passed.
The payload also reports service IDs, start times, and health without printing
container environment variables or credentials.

An independent second Azure Run Command started a fresh client process and passed
every check again in `read_only` mode. The experiment, run, PostgreSQL rows, and
Blob contents remained accessible. Before and after, MLflow container
`4b44ac28fd90` and PostgreSQL container `ae1fe468e987` had identical start times,
were healthy, and had restart counts of zero. No service was recreated or restarted.

The tiny test experiment, run, and Blob are deliberately retained as evidence for
later readback; the experiment and run are tagged `validation_only=true`. Temporary upload/download
files inside the container are removed automatically. No existing experiments,
model versions, registry aliases, artifacts, or database data are deleted or
modified. No Terraform, Compose, Dockerfile, networking, identity, service
deployment, or restart changes are part of this phase.

Local tests extend `tests/test_mlflow_cloud.py` to check the Blob path mapping,
reject unexpected artifact locations, enforce a recheck client with no write
methods, and ensure exception diagnostics cannot reveal secrets. All **41 cloud
tests passed**, with one existing SQLAlchemy deprecation warning. Python and
generated shell syntax checks passed before the live test.

AKS/private HTTPS connectivity, proxy authentication and CA trust, real training
integration, and survival across a service/VM restart remain unverified by this
test. No restart or infrastructure change was authorized or needed here.

## AKS to MLflow connectivity assessment (2026-10-28)

### VERIFIED: existing infrastructure and the current blocker

This assessment used Azure reads, Kubernetes/Helm reads, a read-only VM Run Command,
and a small Python probe fed over stdin to an existing Ray pod. No Terraform,
Azure resources, Kubernetes objects, workloads, certificates, credentials, or live
configuration were created, restarted, replaced, or deleted.

| Component | Observed live state |
| --- | --- |
| AKS | `aks-azure-mlops`, Running / Succeeded; one Ready node |
| Node | `aks-nodepool1-14360190-vmss000000`, private IP `10.224.0.4` |
| AKS network | Azure CNI Overlay; VNet `aks-vnet-10239837`, `10.224.0.0/12`; node subnet `aks-subnet`, `10.224.0.0/16` |
| Pod/service networks | `10.244.0.0/16` / `10.0.0.0/16`; cluster DNS `10.0.0.10` |
| MLflow network | `vnet-mlflow`, `10.20.0.0/24`; `snet-mlflow`, `10.20.0.0/27` |
| MLflow NIC | `nic-mlflow`, static private `10.20.0.4`, no public IP, no NIC-level NSG |
| Peering | `aks-to-mlflow` and `mlflow-to-aks`: Connected, FullyInSync, VNet access enabled |
| Private DNS | `tracking.mlflow.internal -> 10.20.0.4`, TTL 300; both VNet links Completed |
| Routing | Neither subnet has a custom route table; VM effective routes include active `10.224.0.0/12 -> VNetPeering` |
| AKS NSG | `aks-agentpool-10239837-nsg` on the node subnet; no custom rules, default outbound VNet allow |
| MLflow NSG | `nsg-mlflow`: priority 100 allows TCP 443 from `10.224.0.0/16` to `10.20.0.4`; priority 200 denies other inbound traffic |
| Ray | Existing head `mlops-ray-head-pr8ms` and worker `mlops-ray-small-workers-worker-dkzlp` Running in `default` |
| Helm | KubeRay operator 1.7.1 deployed, no user value overrides; managed AKS overlay/identity addons also present |
| Airflow | No running Airflow pod or Airflow Helm release found; project DAG is still local |
| Kubernetes policy | No NetworkPolicy in `default`; the existing policy is confined to `kube-system` konnectivity agents |
| MLflow/PostgreSQL | Healthy; VM listener only `127.0.0.1:5000`; PostgreSQL remains unpublished |

Azure CNI Overlay translates pod traffic leaving the cluster to the node's private
IP. Therefore the existing HTTPS NSG source range is appropriate; no pod-CIDR
allow rule is needed. See [Azure CNI Overlay](https://learn.microsoft.com/en-us/azure/aks/concepts-network-azure-cni-overlay).
CoreDNS forwards external names through `/etc/resolv.conf`; the actual Ray pod
DNS lookup, rather than configuration alone, confirmed the private answer.

**The HTTPS proxy is not deployed.** On the VM, the project proxy Compose file,
Nginx configuration, proxy preflight script, and all four expected files under
`/etc/mlflow/proxy` are absent. Only MLflow and PostgreSQL containers are running,
and there is no port-443 listener. The existing NAT public IP is for outbound
traffic; the MLflow VM has no public endpoint.

The live allowed-host value is
`tracking.mlflow.internal,localhost,localhost:5000,127.0.0.1,127.0.0.1:5000` and
security middleware is enabled. No allowed-host change is required for the
prepared Nginx configuration: it explicitly forwards `Host: tracking.mlflow.internal`
without a port. Do not add the VM IP or disable middleware to solve the absent
listener.

The existing Ray head pod probe returned:

```json
{"addresses":["10.20.0.4"],"checks":{"dns":"passed"},"client_configuration":{"credentials_configured":false,"mlflow_sdk_installed":true,"private_ca_configured":false},"error_type":"ConnectionRefusedError","stage":"tcp_443","status":"pending"}
```

Neither running Ray pod has MLflow environment settings or a CA volume. The
intended `default/mlflow-private-ca` ConfigMap and `default/mlflow-proxy-auth`
Secret do not exist. No secret values were printed or copied.

### PREPARED: private connectivity and the smallest configuration steps

```mermaid
flowchart LR
    client["AKS Airflow task runner / Ray training driver"] -->|"Private DNS + peering, HTTPS 443"| proxy["Nginx on 10.20.0.4 (pending)"]
    proxy -->|"Loopback HTTP 5000"| mlflow["Existing MLflow"]
    mlflow --> postgres["Existing private PostgreSQL"]
    mlflow -->|"Existing VM managed identity"| blob["Existing Azure Blob Storage"]
```

Reuse `compose.mlflow.proxy.yaml` and `nginx.mlflow.conf` already prepared in this
project. They terminate TLS only on `10.20.0.4:443`, require Basic authentication
on UI/API/artifact paths, and forward to the existing loopback MLflow listener.
They need no Terraform, NSG, peering, DNS, database, or storage change. Their VM
delivery and deployment remain subject to approval; the earlier proxy preparation
sections document the protected delivery procedure. No deployment was attempted.

Before that approved deployment, provide an internal-CA-issued server certificate
with DNS SAN `tracking.mlflow.internal`, its matching private key, and the public
CA certificate/chain. A valid chain, hostname, and certificate lifetime must all
be verified. Keep the CA signing key offline; it does not belong on the VM or in
AKS. The existing preflight checks file permissions, key match, SAN, chain, and
lifetime once those files are present. No certificate is available to verify now.

The prepared proxy uses a separate `training_job` Basic account for automated
clients and an `operator` account for people. Store only password hashes at the
proxy and inject client credentials from a namespace-scoped Kubernetes Secret.
Basic authentication must be used over verified TLS; it does not provide
per-experiment authorization. The VM managed identity authenticates Blob access,
not incoming MLflow clients. Existing AKS workload identity for training data
access remains unchanged.

For the future Ray **training driver**, and the actual Airflow **task runner**
when deployed, prepare these settings using the existing environment/mounts
rather than replacing them:

| Setting | Required value/source |
| --- | --- |
| `MLFLOW_TRACKING_URI` | `https://tracking.mlflow.internal` |
| `MLFLOW_REGISTRY_URI` | Same HTTPS URL when registry operations are used |
| `MLFLOW_TRACKING_SERVER_CERT_PATH` | `/etc/mlflow-ca/ca.crt`, mounted read-only from public CA ConfigMap `mlflow-private-ca` |
| `MLFLOW_TRACKING_USERNAME` | `mlflow-proxy-auth` Secret key `username` |
| `MLFLOW_TRACKING_PASSWORD` | Same Secret, key `password` |
| `MLFLOW_TRACKING_INSECURE_TLS` | Unset; never enable it |
| Proxy bypass | Append `tracking.mlflow.internal` to existing `NO_PROXY`/`no_proxy` if HTTP proxies are used; retain existing entries |

MLflow supports these [Basic authentication and certificate settings](https://mlflow.org/docs/latest/tracking/server/#authentication-and-encryption).
The existing YAML example under "Verification, UI access, and AKS trust" already
shows these mounts and Secret references; no duplicate manifest or Helm chart
was added. Objects must exist in the consuming workload's namespace. Do not mount
the server private key, CA signing key, or VM database credentials in clients.

`k8s/train-ray-aks-job.yaml` now enables `--mlflow` with the required tracking
settings and CA/Secret references. Creating the referenced objects and launching
the Job remain separate, unexecuted deployment steps. `src/train_parallel.py`
already logs from the driver; worker credential changes are unnecessary for this
design.

The Airflow integration described in Phase 7 now uses this HTTPS endpoint,
the existing CA and authentication configuration, and the existing AKS training
manifest. It has been validated locally; Airflow deployment remains a separate
step.

### Exact read-only verification commands

The existing `scripts/check_mlflow_proxy.py` now has `--client` mode. It performs
DNS and TCP checks, validates TLS with hostname verification, requires anonymous
API access to return 401, and only then sends credentials for a read-only
`Default` experiment lookup. It follows no redirects and prints no credentials
or response bodies. It installs nothing and makes no MLflow writes. Missing
prerequisites produce a JSON `pending` report and nonzero exit status. Its
`mlflow_sdk_installed` field reports package availability; it does not run an
SDK request or a training job.

Select a currently running Ray head pod and feed the checker over stdin. These
commands were used during this assessment; they do not create a test pod or file
inside the existing pod:

```bash
kubectl --context aks-azure-mlops --request-timeout=20s get nodes
kubectl --context aks-azure-mlops --request-timeout=20s get pods -n default
ray_pod=$(kubectl --context aks-azure-mlops --request-timeout=20s \
  get pods -n default -l ray.io/node-type=head \
  --field-selector=status.phase=Running -o jsonpath='{.items[0].metadata.name}')
test -n "$ray_pod"
kubectl --context aks-azure-mlops --request-timeout=20s \
  exec -i -n default "$ray_pod" -c ray-head -- \
  python - --client < scripts/check_mlflow_proxy.py
```

Until approved credentials/CA mounts are available in that pod, authenticated
success remains pending. If the real task runner is a different pod, run the same
stdin probe there with its namespace and container name after approval; do not
change Ray head credentials merely to make a probe pass.

Read the existing DNS, peering, route, Helm, and listener state without changing it:

```bash
az aks show -g rg-azure-mlops -n aks-azure-mlops \
  --query '{state:provisioningState,power:powerState.code,network:networkProfile}' -o json
az network private-dns record-set a show -g rg-azure-mlops \
  -z mlflow.internal -n tracking --query '{records:aRecords,ttl:ttl}' -o json
az network private-dns link vnet list -g rg-azure-mlops -z mlflow.internal \
  --query '[].{name:name,state:virtualNetworkLinkState}' -o json
az network vnet peering list -g rg-azure-mlops --vnet-name vnet-mlflow \
  --query '[].{name:name,state:peeringState}' -o json
az network vnet peering list -g MC_rg-azure-mlops_aks-azure-mlops_southindia \
  --vnet-name aks-vnet-10239837 --query '[].{name:name,state:peeringState}' -o json
az network nic show-effective-route-table -g rg-azure-mlops -n nic-mlflow \
  --query "value[?nextHopType=='VNetPeering'].{prefixes:addressPrefix,state:state}" -o json
helm --kube-context aks-azure-mlops list --all-namespaces
az vm run-command invoke -g rg-azure-mlops -n vm-mlflow \
  --command-id RunShellScript \
  --scripts "ss -lnt '( sport = :443 or sport = :5000 or sport = :5432 )'" \
  --query 'value[].message' -o tsv
```

Once approved certificates exist on the VM, these read-only commands verify the
certificate chain, intended DNS name, validity, and CA fingerprint before client
trust is configured. Compare the fingerprint over the protected delivery channel:

```bash
openssl verify -CAfile /etc/mlflow/proxy/ca.crt -purpose sslserver \
  -verify_hostname tracking.mlflow.internal /etc/mlflow/proxy/server.crt
openssl x509 -in /etc/mlflow/proxy/server.crt -noout -dates -ext subjectAltName
openssl x509 -in /etc/mlflow/proxy/ca.crt -noout -fingerprint -sha256
```

### PENDING: approval and live HTTPS prerequisites

1. Approve protected certificate/account preparation and deployment of only the
   existing private HTTPS proxy configuration on the existing VM.
2. Validate the actual certificate and fingerprint; deliver public CA trust and
   client Secret references to the intended task runner after separate approval.
3. Repeat the probe from that runner: DNS, TCP 443, trusted TLS, anonymous API
   401, and authenticated API 200 must all pass. Test wrong credentials returning
   401 without printing them.
4. Then verify an authenticated MLflow SDK artifact round trip over this HTTPS
   path before enabling Airflow/Ray training logging. The prior loopback artifact
   test does not establish the HTTPS client path.

Only `scripts/check_mlflow_proxy.py`, `tests/test_mlflow_proxy.py`, and this README
changed in this phase. The VM preflight behavior is preserved. Local checks:
**60 passed, 17 skipped**; skips are opt-in Docker runtime tests. One existing
SQLAlchemy deprecation warning remains. New tests cover private-endpoint checks,
TLS verification, withholding HTTP requests after certificate failure, withholding
credentials until an anonymous 401, and secret-safe pending reports. No containers
or additional Azure resources were created for testing.

## Local HTTPS certificate and account preparation (2026-10-28)

The workstation now has `.mlflow-proxy/` with mode `0700`. All files inside it
have mode `0600`, are owned by the workstation user, and are excluded from Git
and Docker build contexts. No Azure command, file transfer, service deployment,
restart, Terraform operation, or database/artifact change ran in this preparation.

The prepared files are:

- `ca.key`, encrypted with a generated passphrase, and public `ca.crt`.
- `ca.passphrase`, a protected local recovery file. Move its value into your
  password manager and keep it separately from the CA key. Never upload it.
- `server.key`, `server.csr`, `server.ext`, and signed `server.crt`, with DNS SAN
  `tracking.mlflow.internal` and TLS server usage.
- Separate `operator.username` / `operator.password` and
  `training_job.username` / `training_job.password` files. Each password uses
  32 random bytes; none was printed or passed as a command argument.
- `users.htpasswd`, with separate salts and SHA-512-crypt hashes using 100,000 rounds.
- `ca.srl`, OpenSSL's local certificate serial file.
- `prepare_delivery.py`, a local-only helper for encrypted delivery after the
  VM's public transport certificate and its independently checked fingerprint
  become available. It contains no passwords or private keys.

The CA expires **2026-11-27 at 12:24:22 IST**; the server certificate expires
**2026-11-11 at 12:24:22 IST**. The existing VM preflight requires more than ten
days of remaining validity. Recheck near deployment; inspect existing material
before renewing it. This is the existing short demo lifetime, not automatic renewal.

The public CA SHA-256 fingerprint is:

```text
80:79:7D:50:53:A2:24:47:19:93:01:6B:11:19:3A:E2:A7:7B:56:4C:DB:A7:A6:7D:C9:F3:96:A2:EB:71:A1:37
```

Unlike the original procedure above, this explicitly authorized local preparation
generated the server key on the workstation. The CA signing key stays only here.
Do not run the original VM server-key/CSR bootstrap for this certificate or use
the original hash-only delivery script: that path cannot deliver this server key.

The adapted delivery uses OpenSSL CMS AES-256-GCM with RSA-OAEP/SHA-256 to carry
exactly `ca.crt`, `server.crt`, `server.key`, and `users.htpasswd`. This supports
the server key's size and verifies ciphertext integrity. See the
[OpenSSL CMS documentation](https://docs.openssl.org/3.5/man1/openssl-cms/).
The helper excludes the CA key/passphrase and both plaintext account passwords.
Decrypted data is used only after OpenSSL reports successful authentication.

### Prepared staging commands — future actions, not executed

The next command stages only the four existing nonsecret source files: proxy
Compose, Nginx configuration, connectivity checker, and deployment script. The
prepared installer refuses symlinks and differing existing files; inspect any
conflict instead of overwriting it. Review `/tmp/mlflow_proxy_reviewed_files.sh`
first. Run from the project directory only after VM file staging is authorized:

```bash
az vm run-command invoke --resource-group rg-azure-mlops --name vm-mlflow \
  --command-id RunShellScript --scripts @/tmp/mlflow_proxy_reviewed_files.sh
```

After that succeeds, the separately approved transport setup creates only a
temporary root-only recipient key/certificate on the VM. It checks the existing
MLflow networking, refuses existing proxy/transport material, and starts nothing.
Capture its response locally without displaying any private material:

```bash
umask 077
test ! -e .mlflow-proxy/transport_setup_response.json
az vm run-command invoke --resource-group rg-azure-mlops --name vm-mlflow \
  --command-id RunShellScript --scripts @/tmp/mlflow_proxy_transport_setup.sh \
  --output json > .mlflow-proxy/transport_setup_response.json
python3 - <<'PY'
import json
from pathlib import Path
import re

root = Path('.mlflow-proxy')
response = json.loads((root / 'transport_setup_response.json').read_text())
message = '\n'.join(item.get('message', '') for item in response.get('value', []))
certificates = re.findall(r'-----BEGIN CERTIFICATE-----.*?-----END CERTIFICATE-----',
                          message, flags=re.S)
if len(certificates) != 1 or 'Public transport certificate only; no proxy services started' not in message:
    raise SystemExit('Transport setup did not report success; inspect before retrying')
with (root / 'transport.crt').open('x') as output:
    output.write(certificates[0] + '\n')
print('Saved public transport certificate; no private key was transferred')
PY
```

Independently read the VM transport certificate fingerprint through the existing
authenticated administration route; compare it with the local certificate:

```bash
az vm run-command invoke --resource-group rg-azure-mlops --name vm-mlflow \
  --command-id RunShellScript \
  --scripts 'set -eu; openssl x509 -in /etc/mlflow/proxy-transfer/transport.crt -noout -fingerprint -sha256' \
  --query 'value[].message' --output tsv
openssl x509 -in .mlflow-proxy/transport.crt -noout -fingerprint -sha256
```

Use that verified public fingerprint below, without the `sha256 Fingerprint=`
prefix. The helper refuses a mismatch or an existing delivery script:

```bash
export MLFLOW_PROXY_TRANSPORT_SHA256='REPLACE_WITH_VERIFIED_TRANSPORT_CERTIFICATE_FINGERPRINT'
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python .mlflow-proxy/prepare_delivery.py
sh -n .mlflow-proxy/stage_private_files.sh
```

Review the generated ciphertext-only delivery script. After separate protected
file-transfer approval, this command decrypts on the VM, validates the material,
installs it with the existing preflight's required ownership/modes, and runs the
existing checker. It refuses an existing nonempty proxy directory and starts no
services. A failure may leave partial protected files; inspect instead of retrying:

```bash
az vm run-command invoke --resource-group rg-azure-mlops --name vm-mlflow \
  --command-id RunShellScript --scripts @.mlflow-proxy/stage_private_files.sh
```

### Separate future proxy deployment

Only after protected staging passes and deployment is approved:

```bash
az vm run-command invoke --resource-group rg-azure-mlops --name vm-mlflow \
  --command-id RunShellScript --scripts @/tmp/mlflow_proxy_deploy.sh
```

That wrapper pulls the already-pinned image, runs the existing `--check`, then
uses `deploy_mlflow_proxy.py --deploy` to validate Nginx and start only the proxy.
The existing loopback MLflow service, private PostgreSQL mount/network, Blob
destination, managed identities, Host allowlist, and Azure network rules are
unchanged. No public listener or Terraform change is introduced. The small proxy
shares the existing VM; there is no new infrastructure, though image transfer,
logs, and normal VM/network usage still consume existing resources.

After successful deployment, repeat the documented `--client` probe from AKS.
The intended driver still needs the public CA mount and Secret references; these
Kubernetes changes and actual HTTPS API/artifact checks remain future work.
Remove only the new temporary transport key/certificate after verified staging
and deployment, following a separately approved cleanup. Keep the CA signing key
and plaintext account passwords off Azure.

Local preparation validation passed certificate chain/SAN/purpose/lifetime,
server-key matching, encrypted CA loading, correct and incorrect password checks,
and TLS handshakes entirely in memory. Wrong hostnames and untrusted CAs failed.
CMS round-trip recovery, altered-ciphertext rejection, fingerprint mismatch
rejection, exact payload whitelist, and absence of plaintext secrets in the
delivery script passed. A temporary-path guest installation checked validation,
file modes, and refusal to overwrite; it did not claim to test VM ownership or
the real VM preflight. Generated shell and embedded Python syntax passed.
The existing cloud/proxy suite returned **60 passed, 17 skipped** with one existing
SQLAlchemy deprecation warning. Skips are optional Docker runtime checks. Offline
proxy Compose validation passed; no Nginx container was started in this phase.

### AKS Ray training import correction (28 October 2026)

The failed `ray-xgboost-training` driver and the running Ray head/worker used
the same `2.59.0-dashboard-azure-storage-2` image (image ID beginning `fec598281f45`).
That image contains `/app/src/train_model.py`, but its remote connection calls
`ray.init` without a runtime environment. Running `python src/train_parallel.py`
puts `/app/src` on the driver's Python path, so its helpers are imported as
`train_model`. Ray serializes references to those helpers when submitting
`train_sku_remote`. The cluster-side Python processes cannot import that name:
their search path does not contain `/app/src`. The observed traceback fails
during Ray Client's function upload, before SKU training executes.

The current `src/train_parallel.py` already supplies the correction: it uploads
the project root with only `src/` included, and sets `PYTHONPATH=src` relative to
Ray's extracted working directory. This supports both `train_model` and
`src.train_model` imports without relying on the worker image's source version.
No Python source or Dockerfile change is needed. The Job manifest now selects
a new driver image tag so `IfNotPresent` cannot reuse the old image. The existing
Ray cluster image stays unchanged. MLflow HTTPS, the CA mount, Secret references,
workload identity, Blob settings, and all training arguments stay unchanged.

The existing packaging regression test now serializes the actual remote
function using the script-style imports. In a fresh process it reproduces
`ModuleNotFoundError: No module named 'train_model'` without the source, then
deserializes successfully using the staged package and its configured Python
path. It also checks that only source files are packaged and that package-style
imports resolve to those same files.

Run the focused local checks with the project root on `PYTHONPATH`, since the
MLflow test fixture changes into a temporary directory before starting local
Ray workers:

```bash
PYTHONPATH="$PWD" .venv/bin/python -m pytest tests/test_parallel.py \
  tests/test_train_model.py tests/test_mlflow_tracking.py \
  tests/test_azure_blob_storage.py -q
```

Validation: **98 passed**, with 15 dependency warnings. The deserialization
regression also passed inside the rebuilt image with networking disabled
(**1 passed**, 13 deselected). The image was built locally; it was not pushed.
The retry manifest was checked locally, without submitting it to Kubernetes.

For a later approved retry, build and publish only the driver image:

```bash
training_image=mlopsacr1793019684.azurecr.io/azure-mlops-ray:2.59.0-dashboard-azure-storage-import-fix-20261028
docker build -f Dockerfile.aks -t "$training_image" .
az acr login --name mlopsacr1793019684
docker push "$training_image"
```

Prepare a separate Job locally, keeping the failed Job for inspection. These
commands preserve all settings in the existing manifest and change only the
retry's name; the image tag is already updated in that manifest:

```bash
.venv/bin/python - <<'PY'
import json
from pathlib import Path
import yaml

job = yaml.safe_load(Path("k8s/train-ray-aks-job.yaml").read_text())
job["metadata"]["name"] = "ray-xgboost-training-import-fix-20261028"
Path("/tmp/ray-xgboost-training-import-fix-20261028.json").write_text(json.dumps(job, indent=2) + "\n")
PY
kubectl --context aks-azure-mlops -n default create --dry-run=server \
  -f /tmp/ray-xgboost-training-import-fix-20261028.json
```

Only when starting a new training run is approved, execute:

```bash
kubectl --context aks-azure-mlops -n default create \
  -f /tmp/ray-xgboost-training-import-fix-20261028.json
kubectl --context aks-azure-mlops -n default logs -f \
  job/ray-xgboost-training-import-fix-20261028
```

`create` refuses to overwrite an existing retry. No Job deletion, cluster
restart, Terraform change, or Ray worker image rollout is needed.

### Ray Client head-side fork correction (28 October 2026)

The import-fix retry failed earlier than the original Job: inside `ray.init`,
before any SKU task was submitted. The head downloaded the source package and
reported successful runtime environment creation. Its Ray Client proxy then
called `start_specific_server`, which calls `start_ray_client_server` and
`start_ray_process`. On Linux, Ray's `preexec_fn` forces a fork before the new
server executable starts. gRPC's inherited fork handlers crashed in that child.
The matching core dump records SIGSEGV in `grpc/_cython/cygrpc`, with Python's
`PyOS_AfterFork_Child` in another thread. The proxy's later attempt to inspect
the exited child produced `psutil.ZombieProcess`; that is a secondary error.

The driver, head, and worker versions matched: Ray 2.59.0 (commit
`dd83c3a703a5422d0b47f142cb380c6330817608`), Python 3.13.17, and grpcio 1.85.0.
The head and worker had no recorded cgroup OOM kills. This failure does not
justify changing training parameters, installing runtime dependencies, or
increasing production memory. It resembles the upstream
[Ray Client fork issue](https://github.com/ray-project/ray/issues/63202).
The proposed [spawn patch](https://github.com/ray-project/ray/pull/65982) remains
an upstream proposal; this project does not patch Ray's installed Python files.

The smaller correction is `GRPC_ENABLE_FORK_SUPPORT="false"` in the existing
Ray **head container** environment in `k8s/ray-cluster-aks.yaml`. It must be set
before the proxy imports gRPC. Setting it in the training driver or the job's
`runtime_env` is too late to change the existing proxy process. This option
disables gRPC's fork handlers for this fork-then-exec path; it does not disable
authentication, TLS, certificate verification, subprocess file-descriptor
closing, or parent-death cleanup. The worker setting and all images remain
unchanged, as do MLflow HTTPS, CA/Secret references, workload identity, Blob
settings, and resource limits.

A local probe used Docker 29.1.3 and the existing
`2.59.0-dashboard-azure-storage-2` image, with 1 CPU, 2 GiB memory, and no
external network. It exercised Ray's real subprocess launcher from an active
gRPC request handler. The unmodified configuration produced **11 SIGSEGV exits
in 200 starts**; explicitly disabling gRPC fork support produced **200 successful
starts**. Python, Ray, grpcio, and Docker versions were identical between the
two runs. This demonstrates a correction without downgrading Python 3.13;
it does not establish that other Python versions are immune.

A separate end-to-end control with the original configuration failed on its
fifth `ray://` connection, after successful source setup, with `Starting Ray
client server failed` and an empty specific-server error file. There were zero
OOM kills. Depending on whether the proxy reaps the child before inspecting its
command line, the same startup failure can surface as this message or as
`ZombieProcess`.

`tests/test_ray_client_startup.py` checks that the setting is scoped to the head.
Its opt-in tests exercise the busy-gRPC subprocess path and repeated real
`ray://` connections with the existing source-only runtime environment. The
connection test submits only import checks and compares the workers' staged
source hashes against the driver files; it never calls model training or
MLflow/Blob APIs. Run the native tests in a disposable container only:

```bash
docker run --rm --network none --hostname ray-local \
  --add-host ray-local:127.0.0.1 --read-only --memory 4g --cpus 2 \
  --pids-limit 1024 --ulimit core=0 --shm-size 256m \
  --tmpfs /tmp:rw,exec,size=1g \
  --mount "type=bind,src=$PWD/tests,dst=/checks/project/tests,readonly" \
  --mount "type=bind,src=$PWD/src,dst=/checks/project/src,readonly" \
  --mount "type=bind,src=$PWD/k8s,dst=/checks/project/k8s,readonly" \
  --workdir /checks/project --env MLOPS_TEST_RAY_CLIENT_STARTUP=1 \
  --entrypoint python \
  mlopsacr1793019684.azurecr.io/azure-mlops-ray:2.59.0-dashboard-azure-storage-2 \
  -B -m pytest tests/test_ray_client_startup.py -q \
  -p no:cacheprovider --assert=plain
```

The connection fixture combines a head, driver, and import-only task worker in
one local container, so it has more resources than the head-only spawn probe.
These test limits do not change the Kubernetes manifest. Without the opt-in
environment variable, the two native probes are skipped and the manifest check
runs normally.

Validation: **3 passed** in Docker (including 200 successful subprocess starts,
10 successful Ray Client connections, and 10 remote source-import checks), and
**5 passed** for the focused local manifest/runtime/source-packaging checks.
The connection test recorded zero OOM kills. Finite stress checks establish the
observed local improvement; AKS validation remains a future approved step.

No Docker image rebuild is needed for the configuration correction. The running
head must eventually start with the new setting, which requires a separately
approved rollout. **No AKS rollout, cluster restart, image push, Job deletion,
or training retry was performed in this phase.** Do not use the preceding
training retry commands until the head correction has been deployed and
validated in a separately approved step.

## Temporary private MLflow demo relay — prepared, not deployed

This is a temporary transport for local Airflow, not a change to training or
MLflow architecture. `k8s/mlflow-demo-relay.yaml` contains one Pod and its small
standard-library Python program. Keeping the program inside the manifest avoids
a ConfigMap, image build, or file delivery step. The approved destination in the
manifest is fixed at `10.20.0.4:443`; clients cannot choose another destination.
The environment variables are deployment configuration, not request inputs.

The Pod listens only on `127.0.0.1:8443`. Kubernetes port-forward reaches the Pod
network namespace's loopback; other Pods cannot connect to the relay's Pod IP.
There is no Service, Ingress, host port, host network, public IP, certificate,
credential, Azure identity, or mounted Kubernetes API token. Python copies raw
TCP bytes; Nginx remains the TLS and Basic authentication endpoint. Eight
connections, bounded 64 KiB buffers per direction, five-second upstream connect
timeouts, and a five-minute idle timeout limit resource use. Clients must send
their first byte within one second. Readiness connects and closes locally without
opening an MLflow connection. SIGTERM/SIGINT close active connections and stop
the process; interrupted requests must be retried by the client.

The Pod runs as UID/GID 1000, drops all capabilities, disallows privilege
escalation, uses RuntimeDefault seccomp and a read-only root filesystem. The
cached image is pinned by digest and uses `imagePullPolicy: Never`. Its command
starts only Python, not Ray. No Ray objects or existing workloads are modified.

### Read-only findings on October 29, 2026

The existing node had 1900m allocatable CPU, with 1777m requested, and
5932584 KiB allocatable memory, with 4618 MiB requested. The relay's 25m CPU /
32 MiB requests fit that snapshot, leaving 98m CPU and approximately 1144 MiB
unrequested memory. Its limits are 100m CPU / 64 MiB memory. Existing workload
limits already overcommit the node; requests fitting is not proof of reliable
performance during training. Recheck capacity before deployment and rehearsal.
No namespace ResourceQuota or LimitRange was present. The current user could
create Pods and Pod port-forward sessions. The exact image digest in the manifest
was cached on the node and workstation. No new Azure resource or node is needed;
existing compute/network charges and applicable transfer charges still apply.

The workstation and an isolated container of the validated Airflow image could
not resolve/reach the private endpoint directly. An existing Ray Pod resolved it
to `10.20.0.4`, verified the live server against the project CA and trusted
hostname, and received unauthenticated HTTP 401 responses. The live certificate
expires November 11, 2026, after the November 6 demo. Live VM configuration files
were not retrieved, and authenticated remote reads were not repeated in this
preparation phase. No VM Run Command, training, restart, or cloud write was used.

### Local validation

The tests extract the real Python program from the YAML. They test binary
transfers larger than its buffers, concurrent clients, TCP half-close, upstream
failure, termination with open connections, and TLS/authentication end to end.
They create only disposable synthetic certificates and credentials. Wrong
hostnames, IP identity, and untrusted certificates must fail verification.

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q \
  tests/test_mlflow_demo_relay.py -p no:cacheprovider

MLFLOW_RELAY_TEST_IMAGE=mlopsacr1793019684.azurecr.io/azure-mlops-ray@sha256:fec598281f453983c63283b2f005a377c00e18045d26ea9cf2a7f16773c68dfe \
MLFLOW_RELAY_AIRFLOW_TEST_IMAGE=azure-mlops-airflow:3.1.2-local-validated-20261029 \
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -s \
  tests/test_mlflow_demo_relay.py -p no:cacheprovider

kubectl create --dry-run=client --validate=false \
  -f k8s/mlflow-demo-relay.yaml -o name
```

The optional Docker checks use the cached relay image as UID 1000, read-only,
with all capabilities dropped, no privilege escalation, 64 MiB memory and 0.1
CPU. The optional Airflow check reaches a synthetic TLS server through a forwarder
bound only to the Docker bridge gateway, then the actual relay program. It checks
401 without credentials, 401 for invalid credentials, 200 for synthetic valid
credentials, and rejection of wrong hostnames/untrusted CAs. Its ephemeral high
ports avoid privileged workstation changes during testing. Actual local port 443
setup and live AKS port-forward remain post-approval checks. Client dry-run checks
parsing only; it does not establish server admission, scheduling, or connectivity.

Preparation results: **38 passed, 1 skipped** across the relay and existing
Airflow manifest/runtime checks; the skip is an existing opt-in Airflow image
check. All **5 relay tests passed** using the exact cached image under the
proposed CPU/memory limits, including the Airflow Docker bridge TLS check. After
adding the helper's source-subnet restriction, its focused integration test also
passed: a source outside the permitted subnet was rejected and the loopback
relay was inaccessible at the bridge gateway address. Manifest client dry-run,
Python syntax and whitespace checks passed. Disposable relay containers were
removed, and a read-only query confirmed the relay Pod was not deployed.

### Deployment commands — only after separate approval

Recheck the cached digest, node readiness/taints, namespace policies and capacity.
Do not resize or add a node if capacity has changed. A server dry-run may be used
to check admission without persisting a Pod:

```bash
kubectl --context aks-azure-mlops create --dry-run=server \
  -f k8s/mlflow-demo-relay.yaml -o name
```

The exact deployment command creates only this Pod and refuses an existing name:

```bash
kubectl --context aks-azure-mlops create -f k8s/mlflow-demo-relay.yaml
kubectl --context aks-azure-mlops -n default wait \
  --for=condition=Ready pod/mlflow-demo-relay --timeout=90s
```

If the Pod is Pending, ImagePullBackOff or otherwise unhealthy, inspect its
events; stop rather than changing AKS, pulling a new image, or altering Ray. In
terminal 1 keep the tunnel in the foreground:

```bash
kubectl --context aks-azure-mlops -n default port-forward \
  --address 127.0.0.1 pod/mlflow-demo-relay 8443:8443
```

On this Linux workstation, port 443 requires privilege. Use the already installed
`socat` only for the two narrow local listeners; do not run kubectl or Airflow as
root. Check port availability first and do not kill another service. In terminal 2:

```bash
sudo socat TCP4-LISTEN:443,bind=127.0.0.1,reuseaddr,fork,max-children=8 \
  TCP4:127.0.0.1:8443
```

For Docker, create a dedicated **local** internal bridge with automatic IPAM,
avoiding a guessed subnet that might overlap the workstation/VPN. Create it only
if the name does not already exist; inspect and reuse an existing intended bridge.
No Azure network is created. This secondary network does not replace Airflow's
existing network for its metadata database, Kubernetes API, or Blob access:

```bash
docker network create --driver bridge --internal mlflow-demo-access
export MLFLOW_DEMO_GATEWAY="$(docker network inspect mlflow-demo-access \
  --format '{{(index .IPAM.Config 0).Gateway}}')"
export MLFLOW_DEMO_SUBNET="$(docker network inspect mlflow-demo-access \
  --format '{{(index .IPAM.Config 0).Subnet}}')"
```

In terminal 3, using that inspected gateway in the same shell environment:

```bash
sudo socat "TCP4-LISTEN:443,bind=${MLFLOW_DEMO_GATEWAY},range=${MLFLOW_DEMO_SUBNET},reuseaddr,fork,max-children=8" \
  TCP4:127.0.0.1:8443
```

Never bind either helper or kubectl to `0.0.0.0`, `::`, or the LAN address. Only
the intended Airflow task container should join this dedicated bridge. Review
the host firewall as well; socat's source range rejects clients outside this
dedicated subnet, including ordinary LAN and other Docker bridge sources.
Access to the Docker daemon itself remains trusted administrative access.

Before starting the existing local Airflow runtime, add this option to the
existing task-container launch (do not replace its other runtime settings):

```bash
--add-host "tracking.mlflow.internal:${MLFLOW_DEMO_GATEWAY}"
```

After that container exists, attach the secondary network, substituting its real
name in `AIRFLOW_TASK_CONTAINER`:

```bash
docker network connect mlflow-demo-access "$AIRFLOW_TASK_CONTAINER"
```

With LocalExecutor, this is the scheduler/task container. An existing container's
`--add-host` setting requires recreating that local container, preserving its
volumes/configuration. No Airflow container was running during inspection; confirm
the actual launch configuration before starting it. Do not deploy Airflow to AKS.
For the workstation only, add this marked entry to `/etc/hosts`, after checking
there is no conflicting entry; do not change Azure DNS:

```text
127.0.0.1 tracking.mlflow.internal # mlflow-demo-relay
```

Retain `MLFLOW_TRACKING_URI` and `MLFLOW_REGISTRY_URI` as
`https://tracking.mlflow.internal`. Mount **only** `.mlflow-proxy/ca.crt` read-only
at the configured `MLFLOW_TRACKING_SERVER_CERT_PATH` inside Airflow. Ensure the
container UID can read that public certificate; do not mount `.mlflow-proxy/`
as a directory because it contains private material. Inject existing Basic
credentials through the protected local environment configuration, never through
the manifest, image, URL, command arguments, or terminal output. Leave
`MLFLOW_TRACKING_INSECURE_TLS` unset. Append the trusted hostname to existing
`NO_PROXY` and `no_proxy` values without removing existing entries.

### Live acceptance and demo availability

After approval and setup, check the host first (401 expected, no credentials):

```bash
curl --noproxy tracking.mlflow.internal --cacert .mlflow-proxy/ca.crt \
  --silent --show-error --max-time 10 --output /dev/null \
  --write-out '%{http_code}\n' https://tracking.mlflow.internal/health
```

Repeat from the actual task container using its configured CA path. Then use
the existing protected credentials for authenticated read-only experiment,
Registry and existing proxied-artifact reads from both environments. Do not
trigger the DAG or register a model for acceptance. Never use curl `-k`, print
environment variables, or enable verbose authentication logging. The existing
`check_mlflow_proxy.py --client` intentionally expects DNS `10.20.0.4`, so it is
not the checker for this local tunnel mapping; retain it unchanged for AKS.

Keep all three foreground sessions alive and the workstation awake throughout
the demo. The bare Pod restarts its Python process after failure but is not
recreated if deleted or lost with its node. Port-forward does not reconnect
automatically after interruption; stop clients, restore it, and repeat acceptance
checks before proceeding. Readiness verifies the listener, not the remote VM.
Rehearse with the actual task container and monitor relay CPU/memory and Pod
restarts alongside Ray. The finite local tests do not establish peak training
coexistence. If contention occurs, stop the relay; do not change Ray or add nodes.

### Cleanup — only relay-related objects

Stop new local MLflow requests, then Ctrl-C the two socat sessions and the
port-forward session. Check that their forked child processes and listeners have
exited; terminate only recorded demo helper PIDs if needed, never broad `pkill`.
Remove only the marked hosts entry, the demo `--add-host` launch option, and any
demo-only proxy-bypass additions. Do not delete credentials, CA material, data,
Airflow metadata, or any existing Docker network. Disconnect and remove only the
dedicated bridge if this demo created it:

```bash
docker network disconnect mlflow-demo-access "$AIRFLOW_TASK_CONTAINER"
docker network rm mlflow-demo-access
kubectl --context aks-azure-mlops -n default delete pod mlflow-demo-relay \
  --ignore-not-found --wait=true --timeout=30s
```

This cleanup does not stop/delete Ray, MLflow, Nginx, PostgreSQL, the AKS node,
or Azure networking. No deployment or cleanup commands above were executed as
part of preparation.

## Local Airflow Blob authentication using the existing developer login

`Dockerfile.airflow.local-cli` extends the validated Airflow 3.1.2 image with
Microsoft's signed Debian 12 Azure CLI package, pinned to 2.91.0. It leaves the
Airflow and project Python environments unchanged. This local image is separate
from the AKS image; `Dockerfile.airflow`, the Blob helper, and Azure identities
are unchanged. Build from this explicit allowlist so no login files enter Docker:

```bash
tar -cf - Dockerfile.airflow.local-cli scripts/with_azure_cli_login.sh \
  scripts/check_airflow_blob.py |
  docker build --pull=false -f Dockerfile.airflow.local-cli \
    -t azure-mlops-airflow:3.1.2-local-cli-20261029 -
```

`with_azure_cli_login` selects `AzureCliCredential` through
`AZURE_TOKEN_CREDENTIALS`. The existing `DefaultAzureCredential` helper then asks
`az` for a Storage token using the existing developer login. No service principal,
account key, SAS, client secret, or new role assignment is needed. This is local
developer authentication; it does not replace AKS workload identity.

Run the container as the host login owner's numeric UID, with GID 0 as required
by the Airflow image. Mount only the Azure configuration directory read-only.
The wrapper copies the profile, token cache, and optional cloud/HTTP cache into
a mode-0700 directory in tmpfs, with mode-0600 files. Azure CLI can refresh that
private copy without changing the host login or its permissions. The copy is
lost when the container is removed. Do not print it or mount it in other
containers. The container inherits the developer's existing Azure permissions;
only run trusted project code with this login.

This command performs a prefix-filtered listing, checks dataset properties, and
reads one byte without printing the dataset or tokens. It starts no Airflow
service and makes no Blob writes:

```bash
docker run --rm --pull never \
  --user "$(id -u):0" --cap-drop ALL --security-opt no-new-privileges \
  --read-only --memory 768m --cpus 1 \
  --tmpfs /tmp:rw,nosuid,nodev,size=128m,mode=1777 \
  --tmpfs /run/azure-cli:rw,nosuid,nodev,noexec,size=32m,mode=1777 \
  --mount "type=bind,src=$HOME/.azure,dst=/run/azure-login,readonly" \
  --env AZURE_STORAGE_ACCOUNT=mlopsstoragegaurav2026 \
  --entrypoint /usr/local/bin/with_azure_cli_login \
  azure-mlops-airflow:3.1.2-local-cli-20261029 \
  /opt/airflow/mlops-venv/bin/python -m scripts.check_airflow_blob
```

Use Docker's normal outbound bridge for this check. `mlflow-demo-access` is an
internal secondary network and cannot provide Azure Blob or Entra internet
access on its own. When the future scheduler/task container is prepared, retain
its writable workspace and logs, outbound network, MLflow credentials and CA,
and attach the existing MLflow network as previously validated. Use the same
login wrapper and mounts on that task container. Do not start services as part
of this Blob-authentication step.

For the November 6, 2026 demo, check the host login and rerun the container check
shortly before the demo. Access tokens are short-lived; CLI normally refreshes
them using the login cache, but MFA, Conditional Access, revoked sessions, or
expired refresh credentials can require interactive `az login` on the host.
Never assume today's login will work on demo day. After reauthentication,
recreate the task container's temporary login copy before rerunning the check.
Internet access to Entra and Blob endpoints remains necessary. Do not use
`az account get-access-token` directly in the terminal or enable debug logging.

Before local Airflow starts, the remaining phase is a separate PostgreSQL
container/database/login with durable storage, database TLS configuration,
protected Airflow signing/admin configuration, writable workspace/log mounts,
and conservative concurrency/resource limits. Recheck RAM and swap first.
No PostgreSQL or Airflow service is started by these authentication commands.

References: [Microsoft's supported Linux CLI installation](https://learn.microsoft.com/en-us/cli/azure/install-azure-cli-linux)
and [Python credential-chain configuration](https://learn.microsoft.com/en-us/azure/developer/python/sdk/authentication/credential-chains).

Validation on October 29, 2026: local image `f86b0be0aba4` built successfully;
Azure CLI reported 2.91.0; both Python environments passed `pip check`.
The live check passed listing, nonempty dataset properties, and a one-byte read
using the existing helper and developer login. It also verified non-root UID,
CLI-only credential selection, private temporary-cache permissions, rejection
without the login mount, and unchanged host login contents/ownership/modes.
`tests/test_azure_blob_storage.py` and `tests/test_airflow_runtime.py` passed
**38 tests**, including the opt-in real-image PostgreSQL driver check without
a database connection. Mocked checker tests cover missing, empty, and unreadable
datasets. Shell syntax validation passed. No Blob writes, Airflow services,
training, Terraform, or Azure infrastructure changes were performed.

## Isolated local Airflow PostgreSQL 16

`compose.airflow.local.yaml` contains the dedicated metadata database, an
opt-in one-shot database client, and opt-in runtime services described below. It reuses `postgres:16-bookworm` and the
validated CLI-enabled Airflow image with `pull_policy: never`. It does not use
MLflow's Compose project, database, login, volume, or network. Runtime services require the `runtime` profile or an explicit service name.

The Compose project is `azure_mlops_airflow_local`. PostgreSQL stores its data
in `azure_mlops_airflow_local_postgres_data`, mounted at
`/var/lib/postgresql/data`. The internal bridge `airflow-metadata` gives it the
hostname `airflow-postgres`. There is no published database port. The existing
`mlflow-demo-access` network and forwarding remain separate and unchanged.
Docker daemon access remains trusted administration access; an internal bridge
is not a barrier against the host's administrator.

The new `airflow` database belongs to the `airflow` login. The login has no
superuser, database-creation, role-creation, replication, or RLS-bypass privileges
and has a 12-connection limit. Public access to `airflow` is revoked. The local
bootstrap also revokes public CONNECT access to `postgres` and `template1`.
Host authentication permits only the specific database/login pairs needed for
Airflow and PostgreSQL administration, using TLS and SCRAM-SHA-256; other TCP
connections and plaintext connections are rejected. Unix-socket administration
uses peer authentication as the container's `postgres` operating-system user.

Preparation reuses `scripts/airflow_runtime.py` to generate strong random
passwords and Airflow signing keys, and to create the restricted database/login.
No changes to that working helper were needed. Both generated database URLs
retain `verify-full`, including the asynchronous URL's `ssl=verify-full` and
`PGSSLROOTCERT=/etc/airflow-db-ca/ca.crt`. Live checks cover both drivers.

A separate local CA signs a server certificate with the DNS SAN
`airflow-postgres`. Clients receive only the public CA certificate. The server
key is copied from a read-only file mount into server tmpfs with owner
`postgres` and mode 0600, leaving the host key unchanged. The CA key is never
mounted. The server certificate lasts 90 days and the CA lasts 365 days; inspect
expiry before future demos and plan certificate renewal before expiration.
TLS 1.2 is the minimum protocol. This does not alter the MLflow CA or disable
certificate/hostname verification. See [PostgreSQL's TLS setup](https://www.postgresql.org/docs/16/ssl-tcp.html)
and [client verification documentation](https://www.postgresql.org/docs/16/libpq-ssl.html).

Private local inputs live in `.airflow-postgres/` (directory mode 0700) and
`.env.airflow.local` (mode 0600). Private keys and the PostgreSQL administrator
password are mode 0600. Both locations are ignored by Git and excluded from
Docker builds. The server receives its password through `POSTGRES_PASSWORD_FILE`.
The client receives protected environment configuration; Docker administrators
can inspect container environments, so do not share full `docker inspect` or
`docker compose config` output. Use `config --quiet` for validation. Only the
one-time bootstrap command mounts the administrator password into a client.
Never print or commit those files or run shell tracing while using them.

For a **new, unprepared workspace only**, these commands generate new local
configuration and bootstrap the database. Preparation refuses any existing
configuration, and bootstrap refuses an existing database/login. This workspace
has already completed these steps; do not rerun them:

```bash
.venv/bin/python -m scripts.airflow_local_database prepare
docker compose -f compose.airflow.local.yaml config --quiet
docker compose -f compose.airflow.local.yaml up --pull never --no-build \
  -d --wait --wait-timeout 60 postgres
AIRFLOW_LOCAL_UID=$(id -u) docker compose -f compose.airflow.local.yaml run \
  --rm --no-deps \
  --volume "$PWD/.airflow-postgres/postgres.password:/run/secrets/postgres_password:ro" \
  database-client bootstrap
```

Repeat the non-mutating database checks at any time with:

```bash
AIRFLOW_LOCAL_UID=$(id -u) docker compose -f compose.airflow.local.yaml run \
  --rm --no-deps database-client validate
```

The checker connects with both drivers, checks TLS, the restricted login, and
cross-database restrictions, and requires rejection of wrong passwords,
plaintext, incorrect hostnames, and untrusted CAs. Optional `validate --marker
write` creates one test table. After recreating **only this new database
container**, `validate --marker verify` reads and removes the test table. The
normal `validate` command does not create/drop tables. Never use these marker
operations against MLflow or an existing non-demo database.

PostgreSQL has a 512 MiB memory limit and 0.5 CPU limit, with 64 MiB shared
buffers, 4 MiB work memory, 32 MiB maintenance work memory, and 24 server
connections. The one-shot client is limited to 768 MiB and one CPU. Generated
Airflow settings allow one task and one active run at a time, one DAG parser,
and a SQLAlchemy pool of two connections with zero overflow per engine.
For the later runtime phase, begin with limits of 1 GiB for the scheduler/task
container, 768 MiB for the one-worker API server, and 512 MiB for the DAG
processor, in addition to the 512 MiB database. These are initial budgets, not
measured service requirements; recheck RAM/swap and monitor actual use before
starting services. The runtime services are opt-in; see the verified startup procedure below.

The exact next action is the one-time Airflow metadata migration and FAB admin
initialization, **after the user requests that phase**:

```bash
AIRFLOW_LOCAL_UID=$(id -u) docker compose -f compose.airflow.local.yaml run \
  --rm --no-deps --entrypoint python database-client \
  -B -m scripts.airflow_runtime initialize
```

This command uses the restricted Airflow login, not the PostgreSQL administrator.
It initializes only the new metadata database, preserves an existing admin
password, and keeps the DAG paused. It has not been run here. After migration,
prepare the existing LocalExecutor API/scheduler/DAG-processor runtime with the
same protected database configuration, CA mount, signing keys, persistent logs
and shared workspace, execution API URL, and the verified Blob/MLflow mounts and
networks. Validate those settings before starting components; do not trigger the
DAG or launch training as part of metadata initialization.

The named volume survives container recreation and ordinary Compose shutdown.
Do not use `docker compose down --volumes`, delete the volume, or replace the
protected configuration. Keep a secure backup of database data and private
configuration if the demo must survive workstation loss; a local Docker volume
is persistence, not a backup.

Validation on October 29, 2026: the cached PostgreSQL image reported **16.15**;
no image upgrade/pull was performed. The dedicated container is healthy. Both
native driver probes and the actual Airflow 3.1.2 sync/async engines connected
with full certificate/hostname validation using **TLS 1.3**. Wrong passwords,
plaintext, IP/hostname mismatches, untrusted CAs, and cross-database access were
rejected. Administrator checks confirmed both password verifiers use SCRAM
without printing the verifiers. The server's tmpfs key is mode 0600, UID/GID
999/999. A test row survived container recreation using the same named volume;
the test table was then removed. The new database has zero public tables, so
Airflow migrations have not run.

All **43 focused tests passed**, including local preparation/refusal-to-overwrite,
certificate SAN/signature/key matching, private file modes, HBA ordering,
Compose network/volume/resource isolation, existing runtime and Blob regression
tests, and the opt-in image PostgreSQL-driver check. Git-ignore and whitespace
checks passed. Existing container start times/restart counts and the MLflow
bridge's ID, isolation, addresses, and attachments were unchanged. The restricted
socat listener and existing port-forward remained running. No one-shot client
containers remained after validation. Idle PostgreSQL used approximately
17 MiB of its 512 MiB limit at the final sample (about 76 MiB during initial
validation). Host available RAM was 3.6 GiB, with 2.0 GiB swap free; recheck these
changing values before future service startup. No Airflow services, metadata
migrations, training, cloud writes, or infrastructure changes were performed.

### Initialization failure diagnosis and correction

The first initialization attempt failed in the `airflow db migrate` subprocess,
before creating metadata tables. The one-shot client's `--entrypoint python`
bypasses the Airflow image entrypoint's arbitrary-UID setup. In this image,
`HOME=/` made the console script's interpreter unable to find the Airflow
package (`ModuleNotFoundError`). The numeric host UID also has no passwd entry;
after imports were fixed, username lookup raised `AirflowConfigException`.
The client now sets `HOME=/home/airflow`, `USER=airflow`, and `LOGNAME=airflow`.
This preserves the numeric UID, protected mounts, and filesystem permissions.
No image rebuild or credentials/TLS changes are needed.

A full initialization in a separate disposable PostgreSQL instance then exposed
another migration error: `QueuePool limit of size 2 overflow 0 reached`.
Airflow's first-time schema creation holds two sessions while requesting a third
connection. `scripts/airflow_runtime.py` now supplies overflow 1 only to the
initialization subprocesses. The saved environment and ordinary service pool
remain at size 2 with overflow 0. The helper also prints a fixed stage label
before migration and administrator setup; subprocess output remains captured
and never echoed, because it may contain connection strings or credentials.

Diagnostic checks used read-only CLI commands against the persistent database.
Full migrations and administrator/retry validation ran only on a separate
internal Docker network with RAM-backed PostgreSQL data, using the same images,
TLS files, and credentials. That temporary database mounted no persistent volume
and is removed after validation. No Airflow server, scheduler, or DAG processor
was started. The original metadata database remained at zero public tables.

Validation: **46 focused tests passed**, including the real console-script
startup under the host UID, runtime identity configuration, initialization-only
pool headroom, unchanged parent configuration, and secret-safe stage reporting.
Full migration and FAB administrator creation passed in the disposable database.
The administrator password and Admin role were verified without printing the
password or hash, and a second initialization preserved the same user/password.

The safe retry uses the existing protected configuration and corrected sources:

```bash
AIRFLOW_LOCAL_UID=$(id -u) docker compose -f compose.airflow.local.yaml run \
  --rm --no-deps --entrypoint python database-client \
  -B -m scripts.airflow_runtime initialize
```

This retry initializes only local Airflow metadata and authentication. It does
not start Airflow services or trigger the DAG. Do not run `prepare`, `bootstrap`,
reset commands, or volume cleanup to address an initialization failure.

## Verified local Airflow service preparation

Persistent metadata initialization is now complete. Read-only verification found
63 public tables, a populated migration revision, a successful
`airflow db check-migrations`, and an active administrator with the expected
password and Admin role. Initialization was not repeated. A new client verified
the persisted metadata over TLS 1.3. The existing PostgreSQL volume was neither
recreated nor reset.

The Compose `runtime` profile now provides `airflow-api`,
`airflow-dag-processor`, and `airflow-scheduler`, reusing the existing CLI-enabled
image and startup helper. Their shared protected configuration preserves the
same database URLs, CA, signing keys and LocalExecutor. The API uses one worker
and publishes only `127.0.0.1:8080`; the execution endpoint for local tasks is
`http://airflow-api:8080/execution/`. Internal Docker traffic uses the runtime
bridge, while database traffic remains on the existing internal metadata bridge.
Health checks follow [Airflow 3.1.2's health-check guidance](https://airflow.apache.org/docs/apache-airflow/3.1.2/administration-and-deployment/logging-monitoring/check-health.html).

`scripts/start_airflow_local.sh` accepts only the three component names. It
checks migrations before starting a component, without running initialization.
Only the scheduler/task runner receives the existing Azure login, kubeconfig,
MLflow credentials and public CA, and the secondary `mlflow-demo-access` bridge.
The Azure login mount remains read-only and its working copy stays in tmpfs.
MLflow passwords are read from the existing protected files into the child
process environment without printing them. Existing proxy-bypass entries are
preserved when the local service names are appended. No private CA key, Docker
socket, privileged mode, or whole-home mount is used.

Private `.airflow-local/data`, `results`, and `logs` directories are prepared
with the host user's ownership and mode 0700, and ignored by Git/builds. Data
and results are shared by tasks in the single LocalExecutor scheduler container;
all three components share persistent local log files. No DAG logic or training
manifest was changed. Newly discovered DAGs remain paused, have no schedule,
and cannot run until explicitly triggered. Do not trigger or unpause the DAG as
part of startup verification.

The API, processor and scheduler limits are respectively 768 MiB, 512 MiB and
1 GiB RAM, with CPU limits of 0.75, 0.75 and 1. PostgreSQL remains capped at
512 MiB and 0.5 CPU. At inspection the host had eight logical CPUs, about
3.2 GiB available RAM and 2.1 GiB free swap. The additional service limits total
2.25 GiB. These limits fit the observed headroom for staged startup; they do
not replace monitoring actual memory use once services run.

Validation used disposable one-shot containers, without starting any Airflow
service: the scheduler's actual mounts/environment/networks passed a five-task
DAG import, paused-on-creation checks, writable workspace/log checks, zero DAG
runs and recorded import errors, authenticated MLflow experiment/Registry reads
(200; unauthenticated 401), and read-only AKS relay Pod access. The relay Pod was
ready with zero restarts; its existing port-forward and subnet-restricted socat
listener remained running. The DAG is not yet registered in metadata: the
processor will discover it paused. The prepared API environment also passed the
read-only migration-readiness gate.

Focused verification passed 48 regression tests and two additional startup-gate
tests. The gate tests prove that an incomplete migration prevents the component
command from executing. Compose validation and shell syntax checks passed.
No initialization, service startup, DAG trigger, training, cloud write, or
resource provisioning was performed during these checks.

Start components only after confirming PostgreSQL is still healthy and RAM/swap
headroom is similar. These commands start one component at a time and leave
PostgreSQL and existing services untouched (`--no-deps`). They never initialize
or reset metadata:

```bash
free -h
swapon --show
docker compose -f compose.airflow.local.yaml ps postgres

AIRFLOW_LOCAL_UID=$(id -u) docker compose -f compose.airflow.local.yaml \
  --profile runtime up --pull never --no-build --no-deps -d --wait \
  --wait-timeout 120 airflow-api

AIRFLOW_LOCAL_UID=$(id -u) docker compose -f compose.airflow.local.yaml \
  --profile runtime up --pull never --no-build --no-deps -d --wait \
  --wait-timeout 120 airflow-dag-processor

AIRFLOW_LOCAL_UID=$(id -u) docker compose -f compose.airflow.local.yaml \
  --profile runtime up --pull never --no-build --no-deps -d --wait \
  --wait-timeout 120 airflow-scheduler
```

If a component does not become healthy, stop the sequence and inspect it before
starting another. Once all three are healthy, open `http://127.0.0.1:8080` and
use the existing protected administrator credentials. Check state without
triggering a run:

```bash
docker compose -f compose.airflow.local.yaml --profile runtime ps
docker compose -f compose.airflow.local.yaml exec -T airflow-scheduler \
  airflow dags list-import-errors --output json
docker compose -f compose.airflow.local.yaml exec -T airflow-scheduler \
  airflow dags list --output json
docker stats --no-stream
```

Confirm `sku_forecasting_pipeline` is listed paused and import errors are empty.
Do not share full configuration, environments, or raw logs without checking for
sensitive values. The startup commands above were prepared but have not been
executed.

### Corrected scheduler and processor health probes

The initial `CMD-SHELL airflow jobs check ...` probes exceeded their ten-second
budget while importing the Airflow CLI under the configured CPU quotas. Docker
terminated the probe shell, but its Python child remained running and was
adopted by dumb-init. Repeated probes accumulated (19 in the processor and nine
in the scheduler during diagnosis), consumed the CPU quotas, and put the
512 MiB processor under memory pressure before startup completed. There were
no OOM kills, metadata errors, or DAG import errors. Increasing the Compose
wait timeout would not remove those orphaned processes.

The two probes now use direct `CMD` execution of lightweight operations in
`scripts/airflow_runtime.py`. They import only the standard library, query the
existing internal API `/api/v2/monitor/health`, and require both the metadata
status and the specific component heartbeat status to be `healthy`. HTTP 200
alone is not accepted. No Airflow CLI child or shell is launched by a probe.
This uses Airflow's existing heartbeat freshness rules and introduces no new
service, dependency, credential, or database setting.

Only the affected local scheduler and processor containers were stopped and
recreated to remove the accumulated probes. PostgreSQL and the API container
were kept running; database volumes, metadata, administrator credentials, and
TLS configuration were preserved. CPU/memory limits and health-check timeouts
were not raised. Tests cover healthy, unhealthy, absent-heartbeat and database
failure responses, non-200 responses, direct-exec configuration, and avoiding
database imports/subprocesses in probes.

Final validation after the correction: API, scheduler, DAG processor, and
PostgreSQL were healthy. Native API status reported healthy metadata and fresh
scheduler/processor heartbeats. The persisted serialized DAG contained the
expected five tasks, remained paused, had zero runs and zero import errors.
Database connections retained verified TLS 1.3. The processor settled around
137 MiB and scheduler around 165 MiB, without increasing their limits. The
PostgreSQL and API start times were unchanged. Focused tests passed **40 tests**;
two optional standalone-image tests were skipped, while the actual running
services and their probes were validated directly. No metadata initialization,
DAG trigger, training, administrator change, cloud write, or volume deletion was
performed. Continue by inspecting the paused DAG in the local UI; leave it
paused until a separate training/demo execution is explicitly requested.

## Recovery and isolated-data readiness check (2026-10-29)

The workstation rebooted before this check. Docker recorded all four local
Airflow/PostgreSQL containers as exited with code 255 at the same instant while
recovering stale container state on daemon startup. None was marked OOM-killed.
Their restart policies are `no`, so they did not resume automatically. The
reason for the workstation reboot itself is not established. Older API logs
also contain a database pool timeout; this was not established as the shared
exit cause and did not recur during the restored-service checks.

Recovery reused each existing container, in this order: PostgreSQL, API, DAG
processor, scheduler. Between stages, check health and available memory. Before
starting the scheduler, a read-only database query confirmed the DAG was paused
and had zero runs. Use `docker start` with the existing names below; do not use
`down -v`, reset metadata, initialize a new database, or recreate containers:

```bash
docker start azure_mlops_airflow_local-postgres-1
docker inspect --format '{{.State.Health.Status}}' azure_mlops_airflow_local-postgres-1
# Wait for healthy, then start the API and check its health before continuing.
docker start azure_mlops_airflow_local-airflow-api-1
docker start azure_mlops_airflow_local-airflow-dag-processor-1
# Confirm the DAG remains paused with no pending runs before starting the scheduler.
docker start azure_mlops_airflow_local-airflow-scheduler-1
```

The original PostgreSQL volume was preserved. All four services became healthy;
the DAG remained paused with zero runs and zero recorded import errors. Their
combined measured usage was about 555 MiB; host available RAM was about 2.4 GiB,
with 1.1 GiB swap used. Keep concurrency at one and monitor memory during the
eventual first run; these readings do not prove peak task memory will fit.

The existing AKS relay Pod remained ready with zero restarts. Its tunnel was
restored on `127.0.0.1:8443`. The operator restored socat on `172.21.0.1:443`,
restricted to source subnet `172.21.0.0/16`, forwarding to that loopback tunnel.
The exact recovery commands are in the relay section above. Keep both processes
running; neither listener binds a LAN or wildcard address. From the actual
scheduler process environment, AKS Pod reads and Blob listing/properties/one-byte
reads passed. MLflow verified the CA and hostname, rejected unauthenticated
access with 401, and returned 200 for authenticated experiment and candidate
alias reads. Kubernetes training Secret values and CA matched the verified
local files, without printing their contents.

The node had 1900m allocatable CPU and 1802m already requested. The standalone
training manifest still requests 100m. The DAG now prepares only its future
driver Job with a 90m request, retaining the 500m CPU limit, 512 MiB memory
request, and 1 GiB memory limit. That fits the observed 98m CPU headroom with
8m remaining. A request is a scheduling reservation, not a usage cap; performance
under contention is not guaranteed. No live Job, Ray reservation, cluster node,
or Azure resource was changed. Recheck capacity immediately before execution.

Earlier DAG tasks ran scripts that wrote canonical local CSVs and uploaded the
canonical Blob datasets with overwrite enabled. The DAG now uses
`data/airflow_<hash>/` locally and `datasets/runs/airflow_<hash>/` in Blob. Raw
generation and processed CSV writes use exclusive creation; both Blob uploads
use `overwrite=False`. Validation reads only. Clearing a data task whose output
already exists fails safely; use a separately authorized fresh DAG run rather
than deleting or overwriting successful outputs. Partial uploads also fail
safely rather than replacing existing blobs.

The future Airflow Job uses the verified corrected Ray image. Its small inline
driver reads that run's processed Blob into its disposable `/outputs` volume
and calls the image's existing training function with the existing parameters.
It bypasses the image CLI's hardcoded canonical input. The wrapper rejects
unreviewed manifest argument changes. Existing Ray runtime environment setup
is unchanged. Import/wiring checks passed in that exact cached image with
networking disabled and download/training mocked; this was not a training run.

Models and metrics retain per-run paths and non-overwriting Blob uploads.
Retries reattach to the same Job. MLflow creates new runs in the existing
experiment; it does not replace earlier runs. Model registration is disabled,
and registered versions and the candidate alias are only read. No canonical
dataset, existing model, successful result, Registry entry, or experiment was
overwritten during recovery or validation.

Focused validation passed 89 tests with one optional image test skipped. An
expanded suite returned 121 passed, one skipped and seven failures: a local Ray
startup timeout, two CLI checks in the mixed Python environment, and four
socket tests denied by the sandbox. That expanded selection mistakenly included
local training tests using temporary fixtures; no AKS training was submitted.
Do not include training integration tests in a read-only readiness run.
Rerunning only the relay's local socket tests with socket access passed all
five tests. The independent live relay/TLS/authentication checks also passed.

Before any separately approved DAG execution, recheck the paused DAG, zero
unexpected runs, service health, tunnel/listener, authenticated task access,
node request headroom, and host memory. Then request execution explicitly.
Recovery itself does not trigger or unpause the DAG.

## First-run verification blocker (2026-10-30 preflight)

Live metadata now contains `manual__first_controlled_20261029`. Its generation,
validation, preprocessing, and training tasks succeeded. The matching Job
`ray-xgboost-training-77c7c7b4bf4837431b6929b23fc80e8f` completed in 6m28s.
The DAG run failed only at `verify_results`, before its function body ran:
Airflow reserves the argument name `run_id` for execution context. The function
input is now named `training_run_id`; the training/output identity is unchanged.
The new regression test uses Airflow's argument resolver with an actual
`run_id` context key. Focused tests passed **90 tests, with one optional test
skipped**. The same resolver check passed in the running scheduler image.

The DAG remains paused. No task was cleared/retried and no new run was triggered
by this preflight. Do not execute the earlier first-run trigger again. Preserve
the completed Job and all datasets/models/results. The next execution action,
only after separate authorization, should clear **only the failed verification
task** in the existing run and then unpause to let it execute. Do not clear
upstream tasks or create a replacement training run.

Read the existing task states with:

```bash
docker compose -f compose.airflow.local.yaml exec -T airflow-scheduler \
  airflow tasks states-for-dag-run \
  sku_forecasting_pipeline manual__first_controlled_20261029
```

The installed CLI has no run-ID filter for `tasks clear`. Its `--task-regex`
argument is passed to a substring matcher in this version, so the earlier
`^verify_results$` expression matched no tasks. Date filters also cannot match
this manual run's NULL logical date. Use the supported API with explicit run ID
and task/map-index selection instead. Preview only:

```bash
docker exec -i azure_mlops_airflow_local-airflow-scheduler-1 \
  python -B - < scripts/recover_airflow_verification.py
```

The helper validates exactly one failed instance, including its existing UUID,
run ID, task ID and map index. It refuses any other selection. It authenticates
using existing container environment credentials and prints no credentials.
After separate authorization, the exact verification-only recovery command is:

```bash
docker exec -i azure_mlops_airflow_local-airflow-scheduler-1 \
  python -B - --apply < scripts/recover_airflow_verification.py
```

This repeats the preview before clearing, uses the latest DAG version, queues
the existing DAG run, and excludes upstream/downstream tasks and other runs.
The DAG was already unpaused at the recovery investigation; if still unpaused,
the selected task can execute immediately after applying. No additional trigger
or unpause is needed. Monitor the existing run until all five tasks succeed,
then pause it. Pausing does not terminate already running tasks or Jobs.

Live authenticated reads found 100 FINISHED MLflow runs for 100 SKUs, per-run
raw/processed dataset blobs and the result CSV, with candidate version 1 still
READY. The prepared 90m Job and Pod passed server-side dry-run without creating
persistent resources. AKS has 98m CPU and about 1144 MiB memory request headroom;
local available RAM was about 2.1 GiB. Ray is idle, all Airflow services are
healthy, and the relay and restricted local forwarding remain operational.
These are current readiness readings, not authorization to run training again.

## Local Prometheus and Grafana monitoring

This phase adds three local Docker containers. Nothing is installed into AKS.
The existing completed DAG is paused and is not changed by monitoring.

The stack is now running. Prometheus readiness, Grafana health, authenticated
dashboard access and datasource health pass on localhost; all five collector
sources report healthy. UI services require the separate frontend bridge below.
If applying that network correction to an existing deployment, preserve storage
and recreate only the UI services:

```bash
MONITORING_UID=$(id -u) docker compose -f compose.monitoring.local.yaml \
  up -d --no-deps --no-build --pull never --force-recreate prometheus grafana
```

This does not recreate the collector or any existing application service.

```mermaid
flowchart LR
    Grafana --> Prometheus
    Prometheus --> Collector[Read-only collector]
    Collector --> Airflow[Existing Airflow API]
    Collector --> MLflow[Existing MLflow HTTPS API]
    Collector --> Kubernetes[Authenticated Kubernetes API]
    Kubernetes --> Ray[Existing Ray native metrics]
    Collector --> Host[Read-only workstation resource files]
```

`compose.monitoring.local.yaml` runs the pinned Prometheus 3.15.1 and Grafana
13.3.0 images, plus the existing cached Airflow image for its Python and kubectl
binaries. Images for Prometheus and Grafana are pinned by digest. No image build,
Python dependency installation, StatsD bridge, OpenTelemetry collector,
Alertmanager, Pushgateway, node exporter, kube-state-metrics, or Docker socket is
needed. One small collector is necessary because the existing Airflow and
MLflow services have no enabled Prometheus endpoint.

`scripts/monitoring_collector.py` polls once per approximately 60 seconds plus
collection time, caches the result in memory, and serves it privately to
Prometheus. Prometheus scrapes every 60 seconds. Requests have short timeouts;
failed sources emit `mlops_source_up=0` and omit their old samples. The dashboard
shows source health and snapshot age: an old snapshot or absent values are not
evidence of health. This is low-rate monitoring, not an event audit trail.

| Source | Verified endpoint and coverage | Limitation |
| --- | --- | --- |
| Airflow 3.1.2 | Health, authenticated DAG/latest-run/task-instance API reads: paused state, heartbeats, latest run/task status and durations | StatsD/OpenTelemetry export is disabled; no native task-event counters or full run history is collected |
| Ray 2.59 | Both existing Pods expose port 8080 `/metrics`; bounded allowlist of CPU, memory, logical resources, idle-node metrics and Pod readiness | Access goes through authenticated Kubernetes Pod proxy; no public metrics port or new forward is needed |
| MLflow | CA-verified Basic-authenticated experiment and candidate-alias GETs | Authenticated `/metrics` returned 404; existing server was not restarted to enable it. No HTTP latency instrumentation, per-SKU metrics or model drift collection |
| Kubernetes | Existing node/Pod API and metrics-server node usage API | Reservations and measured usage are separate; no new exporter, kubelet credentials, AKS disk metrics or Azure billing metrics |
| Workstation | Available RAM, swap, one-minute load, and filesystem space | Load is not CPU utilization. No per-container accounting or cAdvisor; no Docker socket access |

The Grafana provisioning files connect to Prometheus and load one consolidated
dashboard with pipeline, Ray, and resource sections. Metric queries are in
`monitoring/grafana/mlops_overview.json`. Monitoring starts new time series at
deployment; the latest completed run can be shown from API metadata, but past
resource graphs cannot be reconstructed.

Security and storage:

- Prometheus and Grafana publish only `127.0.0.1:9090` and `127.0.0.1:3000`.
  The collector publishes no host port. Grafana anonymous access/signup,
  telemetry, plugin preinstallation, and alert evaluation are disabled.
- An internal monitoring bridge connects those three containers. Prometheus and
  Grafana also use a separate local `frontend` bridge so Docker can activate
  localhost port publishing; its default host binding is also `127.0.0.1`.
  Internal-only attachment left requested bindings inactive on this Docker
  engine, despite healthy services inside Docker. The collector has no frontend
  attachment or published port. Only the collector joins existing `airflow-runtime` and
  `mlflow-demo-access`. It retains the existing MLflow CA, DNS mapping, restricted
  socat listener and loopback relay; it never disables TLS verification.
- The collector reads only its two Airflow credential files, the existing
  MLflow credentials/CA, and the existing static-certificate kubeconfig. It has
  no Azure login cache or PostgreSQL credentials. Existing accounts/kubeconfig
  have broader privileges than these read operations: they remain trusted local
  credentials, not a newly created least-privilege monitoring identity. No
  account, RBAC or Azure identity changes are made in this phase.
- `--prepare-secrets` copies only the existing Airflow login and creates a random
  Grafana password. `.monitoring/` and files use modes 0700 and 0600 and are
  ignored by Git. Existing files are never overwritten. Grafana runs as the
  host user's UID so it can read its password and write its private data folder.
- Prometheus stores data in its own named volume with two-day/512 MB block
  retention. WAL, head data, compaction space, images and logs need additional
  disk space; 512 MB is not a hard filesystem quota. Grafana uses its own
  `.monitoring/grafana_data/` directory. Existing application volumes are not
  attached. Logs are limited to two 5 MB files per new container.

| Local container | Memory cap | CPU cap |
| --- | --- | --- |
| Collector | 192 MiB | 0.25 |
| Prometheus | 256 MiB | 0.5 |
| Grafana | 384 MiB | 0.5 |
| Total | 832 MiB | 1.25 |

Inspection found 8 logical CPUs. Final readings after image preparation were
about 3.2 GiB available RAM, 77 GiB free disk, and 2.5 GiB swap used (initially
1.8 GiB). CPU load was modest. Recheck available RAM and paging immediately
before deployment. These caps fit observed headroom, but sustained memory use
and Grafana rendering must still be measured after deployment. No monitoring
workload consumes AKS scheduling reservations. Polling existing endpoints has
small nonzero network/CPU cost on the existing services.

Preparation and validation completed:

- Prepared ignored credential/data files locally, without printing credentials.
- Downloaded pinned images; ran only promtool and Grafana's version command,
  never their servers.
- Compose configuration passed. Prometheus 3.15.1 promtool validated scrape
  configuration and all 22 dashboard query expressions.
- A disposable collector with the specified user, networks, mounts, CPU and
  memory limits took a read-only snapshot. All five sources returned up=1;
  Airflow reported the completed paused pipeline and candidate version 1 READY.
- Promtool parsed the 68-series snapshot. Use `check metrics --extended
  --lint=none` for syntax/cardinality validation: Ray's native camel-case labels
  and optional HELP omissions cause style-lint warnings when linting is enabled.
- All **14 focused tests passed**, covering API read-only behavior, failure
  visibility, Kubernetes quantity and reservation calculations (including init
  sidecars), terminal Pod exclusion, native Ray metric filtering, credential
  preservation, local-only exposure and dashboard provisioning structure.
- The existing four Airflow containers stayed healthy. No monitoring daemon,
  new AKS object, training run, dataset write or Registry mutation was started.

Reproduce local static validation:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  .venv/bin/python -B -m pytest tests/test_monitoring.py -q -p no:cacheprovider
docker compose -f compose.monitoring.local.yaml config --quiet
docker run --rm --network none --read-only --memory 128m \
  --entrypoint /bin/promtool \
  --mount "type=bind,src=$PWD/monitoring/prometheus.yaml,dst=/config.yaml,readonly" \
  prom/prometheus:v3.15.1 check config /config.yaml
```

### Deployment commands — prepared only; wait for explicit deployment approval

Run from the project directory, as the owner of the existing local files. Confirm
ports 3000 and 9090 are free, existing Airflow and forwarding are healthy, and
RAM/paging remain acceptable. The private relay and subnet-restricted socat
listener must keep running for MLflow checks. The current kubeconfig must remain
valid and permit GETs for nodes, Pods, metrics-server nodes and Pod proxy.

```bash
export MONITORING_UID="$(id -u)"
export MLFLOW_DEMO_GATEWAY="$(docker network inspect mlflow-demo-access \
  --format '{{(index .IPAM.Config 0).Gateway}}')"
python3 scripts/monitoring_collector.py --prepare-secrets
docker compose -f compose.monitoring.local.yaml config --quiet
docker compose -f compose.monitoring.local.yaml up -d --no-build --pull never
```

The two pinned images and cached Airflow image are already present on this
workstation. On another workstation, explicitly pull the two pinned monitoring
images first; never pull/rebuild/recreate the existing Airflow services. The
Compose file belongs to a separate project and contains no existing service.

Verify after deployment (allow roughly two minutes for collection and scraping):

```bash
docker compose -f compose.monitoring.local.yaml ps
curl --fail http://127.0.0.1:9090/-/ready
curl --fail http://127.0.0.1:3000/api/health
curl --fail --get http://127.0.0.1:9090/api/v1/query \
  --data-urlencode 'query=up{job="mlops"}'
curl --fail --get http://127.0.0.1:9090/api/v1/query \
  --data-urlencode 'query=mlops_source_up'
curl --fail --get http://127.0.0.1:9090/api/v1/query \
  --data-urlencode 'query=time()-mlops_collection_timestamp_seconds'
docker stats --no-stream
```

Expect scrape up=1, five source values=1 and snapshot age below 180 seconds.
Open Grafana at `http://127.0.0.1:3000`, sign in as `monitoring_admin` using the
password in the protected local `.monitoring/grafana.password` file, and open
**MLOps / Azure MLOps overview**. Do not paste credentials into chat or logs.
UI login, dashboard rendering, live retention and sustained memory behavior are
post-deployment checks, not checks already performed.

If monitoring causes pressure or fails, stop only the new project:

```bash
docker compose -f compose.monitoring.local.yaml stop
```

This leaves existing services, monitoring data and all cloud resources intact.
Do not delete volumes, restart applications, enable new cloud monitoring, or
trigger the DAG to diagnose a missing metric. A source_up=0 means investigate
that source's existing authentication/connectivity; it does not mean train again.

References: [Airflow 3.1.2 metric export](https://airflow.apache.org/docs/apache-airflow/3.1.2/administration-and-deployment/logging-monitoring/metrics.html),
[Ray metric collection](https://docs.ray.io/en/latest/cluster/metrics.html),
[MLflow Prometheus option](https://www.mlflow.org/docs/latest/api_reference/cli.html),
[Prometheus configuration](https://prometheus.io/docs/prometheus/latest/configuration/),
and [Grafana provisioning](https://grafana.com/docs/grafana/latest/administration/provisioning/).

## Minimal GitHub Actions CI and deployment review

The CI phase extends `.github/workflows/ci.yml`, `scripts/ci_checks.py`, and
`tests/test_ci.py`. It uses the existing `requirements.ci.txt`; application,
DAG, infrastructure, datasets, and model artifacts are unchanged. The previous
ACR publishing commands in `release.yml` have been replaced with a review-only
manual workflow to match the current no-push/no-deployment boundary.

CI runs on pull requests, pushes to `main`, manual requests, and reusable workflow
calls. The first job installs the small Airflow-constrained CI dependency set,
runs `pip check`, checks Python/YAML/JSON/shell syntax, runs actionlint, runs an
explicit pytest allowlist, and parses all five Compose files. Compose validation
uses temporary copies, an empty temporary environment file, and dummy database
settings; it does not read the workstation `.env` files or start containers.
Kubernetes checks parse every manifest as YAML and run existing Airflow manifest
security tests. These checks do not contact Kubernetes and are not a full schema
or admission-controller validation of every resource or Ray CRD.

After checks pass, two hosted Linux jobs build `Dockerfile` and `Dockerfile.airflow`.
Builds use an allowlisted temporary context and a synthetic build-only CSV, never
canonical datasets, local credentials, or private configuration. Image commands
are not executed and images are not pushed. `Dockerfile.aks` requires a private
ACR base image and `Dockerfile.airflow.local-cli` requires a pre-existing local
image, so neither is built in credential-free CI. Other MLflow image builds are
outside this minimal build matrix. The checks job has a 15-minute timeout and
each build a 30-minute timeout. Builds can fail if runner disk, package downloads,
or dependency resolution exceed those limits; do not solve this by using a live
cluster or self-hosting on the current workstation. Monitor Actions minutes and
keep paid overage disabled for this free-tier project.

The test allowlist covers deterministic data generation, chronological splits,
feature leakage boundaries, mocked Blob calls, Airflow DAG imports and mocked job
submission/verification, local database helper behavior, manifests, monitoring,
and CI safety. DAG import checks use `DagBag`; they do not execute DAG tasks.
Tests invoke selected Python callables with external operations mocked. The two
`MLOPS_TEST_AIRFLOW_IMAGE` Docker runtime checks remain opt-in and skipped by
default. Do not set that variable for this CI suite.

Training suites (`test_train_model.py`, `test_parallel.py`), Ray process probes
(`test_ray_client_startup.py`), MLflow server/tracking tests, and proxy integration
tests are deliberately excluded. Some excluded files contain safe unit tests,
but whole-file exclusion keeps the boundary simple. Proxy tests can start Docker
containers; MLflow tests can write runs/artifacts; Ray tests can launch processes
or train models. Cloud verification scripts require configured external services
and must not be added to CI. No broad `pytest` discovery is used. Terraform was
inspected but no Terraform command is run by these workflows.

### GitHub setup

The current workstation Git root is `/home/sigmoid`, and this project appears as
an untracked subdirectory. Do not use `git add .` from that parent: it includes
unrelated projects and private machine configuration. Before any authorized
publication, use a dedicated repository with this project's files at its root;
GitHub only recognizes workflows in the repository-root `.github/workflows`.
No repository was initialized, staged, committed, or pushed by this CI phase.

Enable Actions with a read-only default token and allow the SHA-pinned checkout
and setup-python actions. No Azure secrets, OIDC permissions, registry login,
or Kubernetes credentials are needed for CI. Require the `checks` and matrix
Docker build status checks in branch protection after their first successful
run. If the default branch is not `main`, adjust the push branch filter. Use
GitHub-hosted runners; avoid exposing the current workstation through a
self-hosted runner. Keep datasets, `.env*`, kubeconfig, Azure CLI caches, private
keys, Terraform state/variable files, and generated artifacts out of Git. Existing
ignore files help, but review the exact publication file list separately.

`release.yml` accepts only `workflow_dispatch`, on the default branch, when
repository variable `ENABLE_DEPLOYMENT_REVIEW` is exactly `true`. Leave it unset
by default. Before enabling review, create environment `azure-release`, restrict
it to the default branch, require a reviewer, and prevent self-review where
available. Merely naming an environment in YAML does not configure approval.
Required-reviewer support depends on repository visibility and GitHub plan:
[GitHub environment protection documentation](https://docs.github.com/en/actions/how-tos/deploy/configure-and-manage-deployments/manage-environments).
If the current plan cannot enforce reviewers, leave review disabled; do not
upgrade or make this project public to enable it. The manual workflow only prints
the deployment boundary; it cannot authenticate, publish, deploy, or train even
if run without environment protection.

### Future Azure OIDC prerequisites — no Azure changes performed

A future separately authorized deployment would reuse an existing Entra application
or user-assigned identity with a narrowly scoped Azure role. An authorized
administrator must configure federation to trust this exact GitHub repository
and protected environment, using issuer `https://token.actions.githubusercontent.com`
and audience `api://AzureADTokenExchange`. Determine the repository's actual
OIDC subject format before configuring trust; do not assume all repositories use
the same format. See [GitHub's Azure OIDC guide](https://docs.github.com/en/actions/how-tos/secure-your-work/security-harden-deployments/oidc-in-azure)
and [Microsoft's Azure Login prerequisites](https://learn.microsoft.com/en-us/azure/developer/github/connect-from-azure-openid-connect).

Only a future approved deployment job would receive `id-token: write` and the
client, tenant, and subscription identifiers through protected environment
configuration. No client secret is needed. It must have no Blob data or MLflow
Registry permissions unless separately justified and approved. No identity,
federation, role assignment, or credential has been created in this phase. The
current workflows contain no Azure login, image push, AKS rollout, Terraform
apply/destroy, Airflow trigger, training entry point, or Registry write. They do
not change Azure access controls; existing production protections remain in place.

Local verification uses the existing Airflow environment with the existing test
packages appended after its packages (neither environment is modified):

```bash
PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
AIRFLOW_HOME=/tmp/mlops-airflow-ci-validation AIRFLOW__CORE__LOAD_EXAMPLES=False \
.venv-airflow/bin/python -B - <<'PY'
import sys
from pathlib import Path
sys.path.append(str(Path('.venv/lib/python3.13/site-packages').resolve()))
from scripts.ci_checks import run_tests
raise SystemExit(run_tests())
PY
.venv-airflow/bin/python -B scripts/ci_checks.py static
.venv-airflow/bin/python -B scripts/ci_checks.py compose
```

The existing local environments use Python 3.13; hosted CI deliberately uses
Python 3.12 with the existing Airflow constraint file. A clean hosted installation
and full Docker builds still require a first authorized GitHub CI run. The exact
next safe step is to review an explicit publication allowlist for a dedicated
project repository; repository creation and pushing remain for a subsequent
authorized action. Deployment
implementation is future work and requires a separate request and approval.

Verification for this change: 160 tests passed, 2 opt-in Docker checks skipped,
and 0 failed. Actionlint 1.7.12 passed for both workflows (download SHA-256 checked
against the workflow pin). Python/YAML/JSON/shell syntax checks and all five
isolated Compose parses passed. `pip check` passed in both existing local virtual
environments. The CI dependency pins were checked against Airflow's published
Python 3.12 constraints; this is not a substitute for a clean runner installation.
Full Docker builds and a hosted workflow run were not performed locally.
