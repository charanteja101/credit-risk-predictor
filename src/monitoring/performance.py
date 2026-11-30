"""Live performance check: join logged predictions with outcome labels that arrive later.

    python -m src.monitoring.performance --labels labels.csv      # columns: reference_id, actual_default

For a credit model the label (did the borrower become 90+ days late within 2 years?) arrives
months or years after the prediction, so this is a delayed check, complementary to drift.
Send ``reference_id`` with each /predict request so predictions can be matched to outcomes.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score

from ..config import load_config
from ..data_engineering.store import read_json, utcnow, write_json
from .logger import read_prediction_log


def compute_performance(preds: pd.DataFrame, labels: pd.DataFrame, baseline_auc: float | None, cfg: dict) -> dict:
    m = cfg["monitoring"]
    df = preds.dropna(subset=["reference_id"]).merge(labels, on="reference_id", how="inner")
    report = {"created_at": utcnow(), "n_matched": int(len(df))}
    if len(df) < m["min_rows"] or df["actual_default"].nunique() < 2:
        report["status"] = "insufficient_data"
        report["note"] = f"need >= {m['min_rows']} matched rows containing both classes"
        return report
    y = df["actual_default"].astype(int)
    auc = float(roc_auc_score(y, df["default_probability"]))
    report.update({
        "roc_auc": auc,
        "pr_auc": float(average_precision_score(y, df["default_probability"])),
        "precision": float(precision_score(y, df["flagged_high_risk"].astype(int), zero_division=0)),
        "recall": float(recall_score(y, df["flagged_high_risk"].astype(int), zero_division=0)),
        "observed_default_rate": float(y.mean()),
        "baseline_roc_auc": baseline_auc,
    })
    drop = (baseline_auc - auc) if baseline_auc is not None else None
    report["auc_drop"] = drop
    report["status"] = "alert" if (drop is not None and drop >= m["auc_drop_alert"]) else "ok"
    return report


def run_performance(cfg: dict, labels_path: Path, log_path: Path | None = None) -> dict:
    preds = read_prediction_log(log_path or cfg["paths"]["prediction_log"])
    labels = pd.read_csv(labels_path)[["reference_id", "actual_default"]]
    labels["reference_id"] = labels["reference_id"].astype(str)
    preds["reference_id"] = preds["reference_id"].astype("object").map(lambda v: None if pd.isna(v) else str(v))
    baseline = None
    cfg_path = Path(cfg["paths"]["models"]) / "serving_config.json"
    if cfg_path.exists():
        baseline = read_json(cfg_path).get("test_auc")
    report = compute_performance(preds, labels, baseline, cfg)
    write_json(report, Path(cfg["paths"]["reports"]) / "monitoring" / "performance_latest.json")
    print(f"[performance] matched {report['n_matched']:,} | status: {report['status']}"
          + (f" | AUC {report['roc_auc']:.3f} (baseline {baseline:.3f})" if "roc_auc" in report and baseline else ""))
    return report


def main():
    ap = argparse.ArgumentParser(description="Performance check on delayed labels")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--log", default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config, smoke=args.smoke)
    run_performance(cfg, Path(args.labels), Path(args.log) if args.log else None)


if __name__ == "__main__":
    main()
