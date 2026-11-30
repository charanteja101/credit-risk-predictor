"""Load a model + its decision threshold from either the local bundle or the MLflow registry.

Resolution order for the model location:
  1. the ``model_uri`` argument
  2. the ``MODEL_URI`` environment variable
  3. ``serving.model_uri`` in configs/config.yaml
  4. the local bundle in ``$MODELS_DIR`` (default ``models/``), written by ``python -m src.train``

Registry URIs: ``models:/<name>@<alias>`` (e.g. ``models:/credit-risk-model@champion``) or ``models:/<name>/<version>``.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import joblib

from ..data import FEATURE_COLUMNS

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
BUNDLE_MODEL = "xgb_credit_risk.joblib"


@dataclass
class ModelBundle:
    model: object
    threshold: float
    version: str
    source: str
    feature_columns: list = field(default_factory=lambda: list(FEATURE_COLUMNS))
    meta: dict = field(default_factory=dict)


def _load_local(models_dir: Path) -> ModelBundle:
    model_path = Path(models_dir) / BUNDLE_MODEL
    cfg_path = Path(models_dir) / "serving_config.json"
    metrics_path = Path(models_dir) / "metrics.json"
    if not model_path.exists() or not (cfg_path.exists() or metrics_path.exists()):
        raise FileNotFoundError(
            f"Trained model not found in {models_dir}. Run `python -m src.pipelines.run_pipeline` "
            "(or `python -m src.train` after the data stages) first."
        )
    # serving_config.json is the contract; metrics.json is the fallback for models trained before it existed
    meta = json.loads(cfg_path.read_text()) if cfg_path.exists() else json.loads(metrics_path.read_text())
    model = joblib.load(model_path)
    cols = list(getattr(model, "feature_names_in_", meta.get("feature_columns", FEATURE_COLUMNS)))
    version = str(meta.get("trained_at", "unknown"))
    return ModelBundle(model, float(meta["threshold"]), f"local@{version}", f"local:{model_path}", cols, meta)


def _load_registry(uri: str) -> ModelBundle:
    import mlflow
    from mlflow import MlflowClient
    from mlflow.artifacts import download_artifacts

    m = re.fullmatch(r"models:/([^@/]+)(?:@([^/]+)|/(\d+))", uri)
    if not m:
        raise ValueError(f"Unsupported model URI {uri!r}; use models:/<name>@<alias> or models:/<name>/<version>")
    name, alias, ver = m.groups()
    client = MlflowClient()
    mv = client.get_model_version_by_alias(name, alias) if alias else client.get_model_version(name, ver)
    model = mlflow.sklearn.load_model(f"models:/{name}/{mv.version}")
    meta = {}
    try:
        path = download_artifacts(run_id=mv.run_id, artifact_path="serving/serving_config.json")
        meta = json.loads(Path(path).read_text())
    except Exception as exc:  # fall back to the version tag written at registration
        tag = (mv.tags or {}).get("threshold")
        if tag is None:
            raise RuntimeError(f"Could not find the decision threshold for {uri}: {exc}") from exc
        meta = {"threshold": float(tag)}
    cols = list(getattr(model, "feature_names_in_", meta.get("feature_columns", FEATURE_COLUMNS)))
    return ModelBundle(model, float(meta["threshold"]), f"{name}/v{mv.version}", uri, cols, meta)


def load_bundle(model_uri: str | None = None, models_dir: Path | None = None) -> ModelBundle:
    uri = model_uri or os.getenv("MODEL_URI")
    if uri is None:
        from ..config import load_config

        uri = load_config()["serving"].get("model_uri")
    if uri and uri.startswith("models:/"):
        return _load_registry(uri)
    return _load_local(models_dir or Path(os.getenv("MODELS_DIR", MODELS_DIR)))
