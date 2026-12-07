FROM python:3.12-slim-bookworm

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY requirements.api.txt ./requirements.api.txt
COPY requirements.torch-cpu.txt ./requirements.torch-cpu.txt
RUN python -m pip install --no-cache-dir -r requirements.api.txt
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu -r requirements.torch-cpu.txt

COPY src/ ./src/

EXPOSE 8000
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
