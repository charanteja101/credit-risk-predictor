"""Append-only prediction log (JSON lines): the raw inputs and outputs of every scored request.

This log is the input to drift monitoring (and, once labels arrive, to performance monitoring).
In production you would ship it to a warehouse or object store; a file keeps the demo self-contained.
"""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from ..data import RAW_FEATURES

_lock = threading.Lock()


def log_predictions(path, request_id: str, model_version: str, records: list[dict], predictions: list[dict],
                    reference_ids: list | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    lines = []
    reference_ids = reference_ids or [None] * len(records)
    for rec, pred, ref in zip(records, predictions, reference_ids):
        lines.append(json.dumps({
            "ts": ts, "request_id": request_id, "model_version": model_version, "reference_id": ref,
            "features": {k: (None if pd.isna(v) else v) for k, v in rec.items()},
            **pred,
        }, default=float))
    with _lock, open(path, "a") as f:
        f.write("\n".join(lines) + "\n")


def read_prediction_log(path) -> pd.DataFrame:
    """Return one row per logged prediction with the 10 raw features flattened into columns."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No prediction log at {path}. Serve some traffic first (see scripts/simulate_traffic.py).")
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows:
        return pd.DataFrame(columns=["ts", "request_id", "model_version", "reference_id", *RAW_FEATURES,
                                     "default_probability", "risk_band", "flagged_high_risk"])
    df = pd.DataFrame(rows)
    feats = pd.DataFrame(list(df.pop("features"))).reindex(columns=RAW_FEATURES)
    return pd.concat([df, feats], axis=1)
