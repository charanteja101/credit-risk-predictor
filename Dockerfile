FROM python:3.11-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl && rm -rf /var/lib/apt/lists/*
WORKDIR /app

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

FROM base AS pipeline
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["python", "-m", "src.pipelines.run_pipeline"]
