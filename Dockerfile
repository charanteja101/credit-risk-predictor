# Two images from one file:
#   docker build --target serve    -t credit-risk-api .       # slim, serves the model over HTTP
#   docker build --target pipeline -t credit-risk-pipeline .  # full environment: pipeline, MLflow, Streamlit
FROM python:3.11-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
# libgomp1: OpenMP runtime that XGBoost needs on slim images; curl: container health checks
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl && rm -rf /var/lib/apt/lists/*
WORKDIR /app

# ---------------------------------------------------------------- serving image
FROM base AS serve
COPY requirements-serve.txt .
RUN pip install -r requirements-serve.txt
COPY configs ./configs
COPY src ./src
COPY models ./models
RUN useradd --create-home app && mkdir -p /app/logs && chown -R app:app /app/logs
USER app
ENV MODELS_DIR=/app/models PREDICTION_LOG=/app/logs/predictions.jsonl
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 CMD curl -fs http://localhost:8000/health || exit 1
CMD ["uvicorn", "src.serving.api:app", "--host", "0.0.0.0", "--port", "8000"]

# ---------------------------------------------------------------- pipeline / tooling image
FROM base AS pipeline
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["python", "-m", "src.pipelines.run_pipeline"]
