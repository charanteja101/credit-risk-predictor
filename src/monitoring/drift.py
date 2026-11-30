"""Data and prediction drift report (PSI against the training-time reference).

    python -m src.monitoring.drift                         # uses logs/predictions.jsonl
    python -m src.monitoring.drift --current batch.csv     # any CSV/parquet with the 10 raw columns
    python -m src.monitoring.drift --fail-on-alert         # exit code 2 if retraining is recommended (cron / CI)

Report: reports/monitoring/drift_<timestamp>.json (+ latest.json).
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from ..config import load_config
from ..data import FEATURE_COLUMNS, RAW_FEATURES, prepare_for_scoring
from ..data_engineering.store import read_json, utcnow, write_json
from .logger import read_prediction_log
from .reference import psi


def psi_status(value: float, warn: float, alert: float) -> str:
    return "alert" if value >= alert else "warn" if value >= warn else "ok"


def compute_drift(reference: dict, features: pd.DataFrame, cfg: dict, scores=None) -> dict:
    m = cfg["monitoring"]
    warn, alert = m["psi_warn"], m["psi_alert"]
    report = {"created_at": utcnow(), "n_current_rows": int(len(features)),
              "n_reference_rows": reference["n_rows"], "thresholds": {"warn": warn, "alert": alert}}
    if len(features) < m["min_rows"]:
        report["summary"] = {"overall": "insufficient_data", "retrain_recommended": False,
                             "note": f"{len(features)} rows < monitoring.min_rows ({m['min_rows']})"}
        return report

    feats = {}
    for col, ref in reference["features"].items():
        value = psi(ref, features[col].to_numpy(dtype=float))
        feats[col] = {"psi": round(value, 5), "status": psi_status(value, warn, alert),
                      "null_rate_reference": round(ref["null_rate"], 4),
                      "null_rate_current": round(float(features[col].isna().mean()), 4)}
    report["features"] = feats

    score_alert = False
    if scores is not None and "score" in reference:
        v = psi(reference["score"], pd.Series(scores).to_numpy(dtype=float))
        report["score"] = {"psi": round(v, 5), "status": psi_status(v, warn, alert)}
        score_alert = report["score"]["status"] == "alert"

    n_alert = sum(f["status"] == "alert" for f in feats.values())
    n_warn = sum(f["status"] == "warn" for f in feats.values())
    retrain = score_alert or n_alert >= m["retrain_if_alert_features"]
    overall = "alert" if (n_alert or score_alert) else "warn" if n_warn else "ok"
    report["summary"] = {
        "overall": overall, "n_alert_features": n_alert, "n_warn_features": n_warn,
        "drifted_features": sorted((c for c, f in feats.items() if f["status"] == "alert"),
                                   key=lambda c: -feats[c]["psi"]),
        "retrain_recommended": bool(retrain),
    }
    return report


def _load_current(path: Path):
    """Return (feature matrix, scores or None)."""
    if path.suffix == ".jsonl":
        df = read_prediction_log(path)
        scores = df["default_probability"] if "default_probability" in df else None
    else:
        df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
        scores = df["default_probability"] if "default_probability" in df else None
    missing = [c for c in RAW_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Current data is missing raw columns: {missing}")
    if len(df) == 0:
        return pd.DataFrame(columns=FEATURE_COLUMNS), None
    return prepare_for_scoring(df[RAW_FEATURES]), scores


def run_drift(cfg: dict, current: Path | None = None, reference_path: Path | None = None) -> dict:
    ref = read_json(reference_path or Path(cfg["paths"]["models"]) / "reference_stats.json")
    features, scores = _load_current(Path(current or cfg["paths"]["prediction_log"]))
    report = compute_drift(ref, features, cfg, scores)
    out_dir = Path(cfg["paths"]["reports"]) / "monitoring"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    write_json(report, out_dir / f"drift_{stamp}.json")
    write_json(report, out_dir / "latest.json")
    s = report["summary"]
    print(f"[drift] {report['n_current_rows']:,} rows | overall: {s['overall']} | retrain recommended: {s['retrain_recommended']}")
    for c in s.get("drifted_features", []):
        print(f"  ALERT {c}: PSI {report['features'][c]['psi']}")
    return report


def main():
    ap = argparse.ArgumentParser(description="Drift report vs. the training reference")
    ap.add_argument("--current", default=None, help="prediction log (.jsonl) or CSV/parquet with the 10 raw columns")
    ap.add_argument("--reference", default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--fail-on-alert", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config, smoke=args.smoke)
    report = run_drift(cfg, Path(args.current) if args.current else None,
                       Path(args.reference) if args.reference else None)
    if args.fail_on_alert and report["summary"]["retrain_recommended"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
