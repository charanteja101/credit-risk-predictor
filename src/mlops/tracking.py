"""Thin MLflow wrapper for experiment tracking.

If MLflow is not installed (or disabled in the config / with --no-mlflow) every method is a
no-op, so the pipeline still runs and the local model bundle is still written.
"""

from __future__ import annotations

import os
from pathlib import Path


def _flatten(prefix: str, d: dict) -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}" if not prefix else f"{prefix}_{k}"
        if isinstance(v, dict):
            out.update(_flatten(key, v))
        elif isinstance(v, (list, tuple)) and v and all(isinstance(x, (int, float)) for x in v) and len(v) == 2:
            out[f"{key}_low"], out[f"{key}_high"] = float(v[0]), float(v[1])
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out[key] = float(v)
    return out


class Tracker:
    def __init__(self, cfg: dict, run_name: str, enabled: bool = True):
        self.cfg = cfg
        self.run_name = run_name
        self.mlflow = None
        self.run_id = None
        if enabled and cfg["mlflow"].get("enabled", True):
            try:
                import mlflow

                self.mlflow = mlflow
            except ImportError:
                print("[mlflow] not installed: experiment tracking disabled (pip install mlflow)")

    @property
    def active(self) -> bool:
        return self.mlflow is not None

    def __enter__(self):
        if self.active:
            m = self.cfg["mlflow"]
            self.mlflow.set_tracking_uri(m["tracking_uri"])
            self.mlflow.set_experiment(m["experiment"])
            run = self.mlflow.start_run(run_name=self.run_name)
            self.run_id = run.info.run_id
            print(f"[mlflow] run {self.run_id[:8]} | {m['tracking_uri']} | experiment '{m['experiment']}'")
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.active:
            self.mlflow.end_run(status="FAILED" if exc_type else "FINISHED")
        return False

    def tags(self, d: dict):
        if self.active:
            self.mlflow.set_tags({k: str(v) for k, v in d.items()})

    def params(self, d: dict):
        if self.active:
            self.mlflow.log_params({k: (str(v) if not isinstance(v, (int, float, str)) else v) for k, v in d.items()})

    def metrics(self, d: dict):
        if self.active:
            self.mlflow.log_metrics(_flatten("", d))

    def artifact(self, path, artifact_path: str | None = None):
        if self.active and Path(path).exists():
            self.mlflow.log_artifact(str(path), artifact_path)

    def artifacts_dir(self, path, artifact_path: str | None = None):
        if self.active and Path(path).exists():
            self.mlflow.log_artifacts(str(path), artifact_path)

    def dict(self, obj: dict, artifact_file: str):
        if self.active:
            self.mlflow.log_dict(obj, artifact_file)

    def model(self, model, X_example, name: str = "model"):
        """Log the fitted estimator in MLflow's sklearn flavour (XGBClassifier follows the sklearn API)."""
        if not self.active:
            return None
        from mlflow.models import infer_signature

        sig = infer_signature(X_example, model.predict_proba(X_example)[:, 1])
        self.mlflow.sklearn.log_model(
            model, artifact_path=name, signature=sig, serialization_format="cloudpickle"
        )
        return f"runs:/{self.run_id}/{name}"


def git_sha() -> str:
    sha = os.getenv("GIT_SHA")
    if sha:
        return sha
    try:
        import subprocess

        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL,
                                       text=True).strip()
    except Exception:
        return "unknown"
