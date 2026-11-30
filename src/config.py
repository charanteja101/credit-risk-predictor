"""Configuration loader shared by every stage (data engineering, training, serving, monitoring)."""

from __future__ import annotations

import copy
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "config.yaml"
SMOKE_DIR = ".smoke"


def _deep_update(base: dict, upd: dict) -> dict:
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_config(path=None, smoke: bool = False, overrides: dict | None = None) -> dict:
    """Load the YAML config and resolve every entry under ``paths`` to an absolute Path.

    smoke=True applies the ``smoke`` block (synthetic data, tiny search) and rebases all
    output paths under ``.smoke/`` so a smoke run can never overwrite real data or models.
    """
    path = Path(path or os.getenv("CRP_CONFIG", DEFAULT_CONFIG))
    cfg = yaml.safe_load(path.read_text())
    smoke_block = cfg.pop("smoke", {})
    cfg["synthetic"] = False
    cfg["smoke"] = bool(smoke)
    if smoke:
        _deep_update(cfg, copy.deepcopy(smoke_block))
    if overrides:
        _deep_update(cfg, overrides)

    base = ROOT / SMOKE_DIR if smoke else ROOT
    resolved = {}
    for key, rel in cfg["paths"].items():
        # the real source file is an input: never rebased
        resolved[key] = (ROOT / rel) if key == "source_csv" else (base / rel)
    cfg["paths"] = resolved
    if smoke:  # keep experiments and the registry of a smoke run separate as well
        cfg["mlflow"]["tracking_uri"] = f"sqlite:///{base / 'mlflow.db'}"
        cfg["mlflow"]["experiment"] = cfg["mlflow"]["experiment"] + "-smoke"
    cfg["mlflow"]["tracking_uri"] = os.getenv("MLFLOW_TRACKING_URI", cfg["mlflow"]["tracking_uri"])
    return cfg
