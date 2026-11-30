"""FastAPI service for real-time credit-risk scoring.

    uvicorn src.serving.api:app --host 0.0.0.0 --port 8000

Endpoints
  GET  /health        liveness (process is up)
  GET  /ready         readiness (a model is loaded)  -> 503 otherwise
  GET  /model/info    which model version/threshold is being served
  POST /predict       score one borrower
  POST /predict/batch score up to serving.max_batch_size borrowers
  GET  /metrics       Prometheus metrics
  POST /model/reload  reload the model (e.g. after promoting a new champion); needs ADMIN_API_KEY

Environment
  MODEL_URI        models:/credit-risk-model@champion to serve from the MLflow registry (default: local bundle)
  API_KEY          if set, /predict* require the header  X-API-Key: <value>
  ADMIN_API_KEY    enables /model/reload (header X-Admin-Key)
  PREDICTION_LOG   path of the JSONL prediction log (default from config)
"""

from __future__ import annotations

import hmac
import os
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Histogram, generate_latest

from ..config import load_config
from ..monitoring.logger import log_predictions
from .loader import load_bundle
from .schemas import BatchRequest, BatchResponse, Borrower, Prediction, PredictResponse
from .service import predict_records

# A module-level registry (not the global default) so reloading this module, as the tests do,
# creates fresh metrics instead of raising DuplicateTimeseries.
METRICS = CollectorRegistry()
PREDICTIONS = Counter("crp_predictions_total", "Predictions served", ["risk_band"], registry=METRICS)
SCORES = Histogram("crp_default_probability", "Predicted default probability",
                   buckets=[0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0], registry=METRICS)
LATENCY = Histogram("crp_request_latency_seconds", "Scoring latency", ["endpoint"], registry=METRICS)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.cfg = load_config()
    app.state.bundle = None
    app.state.load_error = None
    try:
        app.state.bundle = load_bundle()
        print(f"[api] serving {app.state.bundle.version} from {app.state.bundle.source}")
    except Exception as exc:  # stay up but report not-ready, so orchestrators can see why
        app.state.load_error = str(exc)
        print(f"[api] model NOT loaded: {exc}")
    yield


app = FastAPI(title="Credit Risk Predictor API", version="1.0.0", lifespan=lifespan)


def require_api_key(x_api_key: str | None = Header(default=None)):
    expected = os.getenv("API_KEY")
    if expected and not hmac.compare_digest(x_api_key or "", expected):
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")


def _bundle():
    b = app.state.bundle
    if b is None:
        raise HTTPException(status_code=503, detail=f"Model not loaded: {app.state.load_error}")
    return b


def _log_path():
    return os.getenv("PREDICTION_LOG") or app.state.cfg["paths"]["prediction_log"]


def _score(records: list[dict], endpoint: str, reference_ids: list | None = None):
    bundle = _bundle()
    t0 = time.perf_counter()
    preds = predict_records(bundle, records)
    LATENCY.labels(endpoint).observe(time.perf_counter() - t0)
    for p in preds:
        PREDICTIONS.labels(p["risk_band"]).inc()
        SCORES.observe(p["default_probability"])
    request_id = uuid.uuid4().hex
    if app.state.cfg["serving"].get("log_predictions", True):
        try:
            log_predictions(_log_path(), request_id, bundle.version, records, preds, reference_ids)
        except OSError as exc:  # never fail a prediction because logging failed
            print(f"[api] prediction log write failed: {exc}")
    return bundle, request_id, preds


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
def ready():
    b = _bundle()
    return {"status": "ready", "model_version": b.version}


@app.get("/model/info")
def model_info():
    b = _bundle()
    return {"model_version": b.version, "source": b.source, "threshold": b.threshold,
            "n_features": len(b.feature_columns), "trained_at": b.meta.get("trained_at"),
            "data_sha256": b.meta.get("data_sha256"), "test_auc": b.meta.get("test_auc")}


@app.post("/predict", response_model=PredictResponse, dependencies=[Depends(require_api_key)])
def predict(borrower: Borrower):
    bundle, request_id, preds = _score([borrower.to_raw()], "predict", [borrower.reference_id])
    return PredictResponse(request_id=request_id, model_version=bundle.version,
                           threshold=bundle.threshold, **preds[0])


@app.post("/predict/batch", response_model=BatchResponse, dependencies=[Depends(require_api_key)])
def predict_batch(req: BatchRequest):
    limit = app.state.cfg["serving"]["max_batch_size"]
    if len(req.borrowers) > limit:
        raise HTTPException(status_code=413, detail=f"Batch too large: {len(req.borrowers)} > {limit}")
    bundle, request_id, preds = _score([b.to_raw() for b in req.borrowers], "predict_batch",
                                      [b.reference_id for b in req.borrowers])
    return BatchResponse(request_id=request_id, model_version=bundle.version, threshold=bundle.threshold,
                         predictions=[Prediction(**p) for p in preds])


@app.get("/metrics")
def metrics():
    return Response(generate_latest(METRICS), media_type=CONTENT_TYPE_LATEST)


@app.post("/model/reload")
def reload_model(x_admin_key: str | None = Header(default=None)):
    expected = os.getenv("ADMIN_API_KEY")
    if not expected:
        raise HTTPException(status_code=403, detail="Reload disabled: set ADMIN_API_KEY to enable it")
    if not hmac.compare_digest(x_admin_key or "", expected):
        raise HTTPException(status_code=401, detail="Invalid or missing X-Admin-Key")
    try:
        app.state.bundle = load_bundle()
        app.state.load_error = None
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Reload failed, still serving previous model: {exc}")
    return {"status": "reloaded", "model_version": app.state.bundle.version}
