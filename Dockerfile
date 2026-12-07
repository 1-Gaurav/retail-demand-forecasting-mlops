FROM node:24.22.1-bookworm-slim AS frontend

WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY launcher/ ./launcher/
RUN npm run launcher:build -- --public

FROM python:3.13.11-slim-bookworm

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FORECAST_PUBLIC_UI=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1

COPY requirements.render.txt .
RUN pip install --no-cache-dir --only-binary=:all: -r requirements.render.txt

ARG FORECAST_BUNDLE_URL=https://github.com/1-Gaurav/retail-demand-forecasting-mlops/releases/download/forecast-models-v1/render-models.zip
ARG FORECAST_BUNDLE_SHA256=aff95e2c2cf57c328afeae9dc9c8c20f1d2306b052bde5d96408bf1eec538ea6
ARG FORECAST_HISTORY_URL=https://github.com/1-Gaurav/retail-demand-forecasting-mlops/releases/download/forecast-models-v1/render-history.json.gz
ARG FORECAST_HISTORY_SHA256=ebf93ea8eadd69e0ecd14f559f8aa40ef0cfa03d7f454c991268e8c352f468c6

COPY scripts/render_models.py scripts/
RUN python -m scripts.render_models fetch \
    && python -m scripts.render_models fetch-history \
    && chmod 0444 results/render-models.zip results/render-history.json.gz

COPY src/render_api.py src/
COPY --from=frontend /app/.launcher/public-ui/ .launcher/public-ui/
USER 10001:10001
EXPOSE 10000
CMD ["sh", "-c", "exec uvicorn src.render_api:app --host 0.0.0.0 --port ${PORT:-10000} --limit-concurrency 12"]
