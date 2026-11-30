.PHONY: help install data pipeline smoke train register serve test lint drift simulate simulate-drift docker-build up down mlflow-ui

help:  ## list targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-16s %s\n", $$1, $$2}'

install:  ## install the full environment
	pip install -r requirements-dev.txt

data:  ## stage 1: data engineering only (ingest, clean, validate, transform, store)
	python -m src.pipelines.run_pipeline --stages ingest,clean,validate,transform,store

pipeline:  ## all stages on the real dataset (data -> features -> train -> register)
	python -m src.pipelines.run_pipeline

smoke:  ## whole chain on synthetic data in .smoke/ (about a minute, no dataset needed)
	python -m src.pipelines.run_pipeline --smoke

train:  ## stage 2 only (needs stage 1 outputs)
	python -m src.pipelines.run_pipeline --from-stage features

register:  ## register the last trained model and run the promotion gate
	python -m src.mlops.registry register

serve:  ## run the API locally on :8000 (docs at /docs)
	uvicorn src.serving.api:app --reload --port 8000

test:  ## unit and integration tests
	python -m pytest -q

lint:  ## ruff
	ruff check .

simulate:  ## send 2000 normal requests to the API, then: make drift
	python scripts/simulate_traffic.py --n 2000

simulate-drift:  ## send 2000 requests from a shifted population
	python scripts/simulate_traffic.py --n 2000 --drift

drift:  ## drift report on logs/predictions.jsonl (exit code 2 if retraining is recommended)
	python -m src.monitoring.drift --fail-on-alert

docker-build:  ## build the API and pipeline images
	docker build --target serve -t credit-risk-api . && docker build --target pipeline -t credit-risk-pipeline .

up:  ## MLflow + API in Docker
	docker compose up -d --build mlflow api

down:
	docker compose --profile train --profile monitoring --profile app down

mlflow-ui:  ## local MLflow UI on :5000 (when not using docker compose)
	mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
