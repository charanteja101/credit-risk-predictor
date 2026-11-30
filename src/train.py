"""Stage 2 (model selection, training, evaluation) and the tracking half of stage 3.

Reads the gold train/test tables written by ``src.features`` and ``src.split``:

    python -m src.train                     # full-size run, logs to MLflow
    python -m src.train --smoke             # synthetic data, tiny search (run the pipeline first)
    python -m src.train --no-mlflow         # local bundle only

For the whole chain (ingest -> ... -> register) use ``python -m src.pipelines.run_pipeline``.

Outputs (models dir): xgb_credit_risk.joblib, logreg_baseline.joblib, metrics.json,
serving_config.json, reference_stats.json, run_info.json, figures/*.png
Plus the scored test set for SQL / Power BI, and an MLflow run with params, metrics, figures and model.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from .config import load_config
from .data import FEATURE_COLUMNS, ID_COL, TARGET
from .data_engineering.ingest import load_manifest
from .data_engineering.store import read_json, read_table, table_path, utcnow, write_json
from .evaluate import (
    assign_risk_band,
    bootstrap_ci,
    plot_cm,
    plot_eda,
    plot_importance,
    plot_pr,
    plot_roc,
)
from .mlops.tracking import Tracker, git_sha
from .models import best_f1_threshold, tune_candidate, tune_logistic_regression
from .monitoring.reference import build_reference

warnings.filterwarnings("ignore")

BUNDLE_MODEL = "xgb_credit_risk.joblib"   # name kept for backward compatibility with app.py / README
BUNDLE_BASELINE = "logreg_baseline.joblib"


def train(cfg: dict, tracker: Tracker | None = None) -> dict:
    t0 = time.time()
    tracker = tracker or Tracker(cfg, "train", enabled=False)
    t = cfg["training"]
    models_dir = Path(cfg["paths"]["models"])
    fig_dir = models_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    gold_dir = Path(cfg["paths"]["gold"])

    train_df = read_table(table_path(gold_dir, "train", cfg))
    test_df = read_table(table_path(gold_dir, "test", cfg))
    X_tr, y_tr = train_df[FEATURE_COLUMNS], train_df[TARGET].astype(int)
    X_te, y_te = test_df[FEATURE_COLUMNS], test_df[TARGET].astype(int)
    feat_manifest = read_json(gold_dir / "feature_manifest.json")
    data_sha = load_manifest(cfg)["data_sha256"]
    print(f"[train] {len(X_tr):,} train | {len(X_te):,} test | {X_tr.shape[1]} features | data {data_sha[:12]}")

    # EDA figure from the bronze (raw) and silver (clean) layers
    raw = read_table(table_path(cfg["paths"]["bronze"], "borrowers", cfg))
    silver = read_table(table_path(cfg["paths"]["silver"], "borrowers_curated", cfg))
    plot_eda(raw, silver, fig_dir)

    tracker.tags({"stage": "train", "git_sha": git_sha(), "data_sha256": data_sha,
                  "features_sha256": feat_manifest["features_sha256"], "candidate": t["candidate"],
                  "synthetic": cfg.get("synthetic", False)})
    tracker.params({"seed": cfg["seed"], "test_size": t["test_size"], "cv_folds": t["cv_folds"],
                    "n_iter": t["n_iter"], "n_features": len(FEATURE_COLUMNS),
                    "n_train": len(X_tr), "n_test": len(X_te)})

    cv = StratifiedKFold(n_splits=t["cv_folds"], shuffle=True, random_state=cfg["seed"])

    print("\n[baseline] Tuning Logistic Regression ...")
    lr_search = tune_logistic_regression(X_tr, y_tr, cv)
    lr = lr_search.best_estimator_
    print(f"  best C = {lr_search.best_params_['clf__C']} | CV ROC-AUC = {lr_search.best_score_:.4f}")

    print(f"\n[{t['candidate']}] Randomized search ...")
    search = tune_candidate(t["candidate"], X_tr, y_tr, cv, t["n_iter"])
    best = search.best_estimator_
    print(f"  best CV ROC-AUC = {search.best_score_:.4f}")
    print(f"  best params     = {search.best_params_}")

    # Threshold is chosen on out-of-fold TRAIN predictions so the test set is never used for it.
    oof = cross_val_predict(best, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
    thr = best_f1_threshold(y_tr, oof)
    print(f"\n[threshold] F1-optimal threshold (from OOF train preds) = {thr:.3f}")

    p_x = best.predict_proba(X_te)[:, 1]
    p_l = lr.predict_proba(X_te)[:, 1]
    auc_x, auc_l = roc_auc_score(y_te, p_x), roc_auc_score(y_te, p_l)
    ap_x, ap_l = average_precision_score(y_te, p_x), average_precision_score(y_te, p_l)
    lift = (auc_x - auc_l) / auc_l * 100
    pred = (p_x >= thr).astype(int)
    cm = confusion_matrix(y_te, pred)
    ci_x, ci_l, ci_lift = bootstrap_ci(y_te.values, p_x, p_l, n_boot=t["bootstrap_resamples"], seed=cfg["seed"])

    # NOTE: "xgb_*" metric keys are kept for compatibility with app.py and the dashboard even
    # when the candidate family is hist_gb (smoke runs); model_family says which one it was.
    metrics = {
        "model_family": t["candidate"],
        "trained_at": utcnow(),
        "data_sha256": data_sha,
        "git_sha": git_sha(),
        "n_rows_clean": int(feat_manifest["n_rows"]),
        "n_features": int(X_tr.shape[1]),
        "default_rate": float(feat_manifest["default_rate"]),
        "n_train": int(len(X_tr)),
        "n_test": int(len(X_te)),
        "xgb_cv_auc": float(search.best_score_),
        "xgb_test_auc": float(auc_x),
        "xgb_test_auc_95ci": ci_x,
        "lr_cv_auc": float(lr_search.best_score_),
        "lr_test_auc": float(auc_l),
        "lr_test_auc_95ci": ci_l,
        "auc_lift_pct": float(lift),
        "auc_lift_pct_95ci": ci_lift,
        "xgb_test_pr_auc": float(ap_x),
        "lr_test_pr_auc": float(ap_l),
        "threshold": thr,
        "accuracy": float(accuracy_score(y_te, pred)),
        "majority_class_accuracy": float(1 - y_te.mean()),
        "precision": float(precision_score(y_te, pred, zero_division=0)),
        "recall": float(recall_score(y_te, pred, zero_division=0)),
        "f1": float(f1_score(y_te, pred, zero_division=0)),
        "confusion_matrix": cm.tolist(),
        "best_params": {k: (v.item() if hasattr(v, "item") else v) for k, v in search.best_params_.items()},
        "lr_best_C": float(lr_search.best_params_["clf__C"]),
    }
    imp = np.asarray(getattr(best, "feature_importances_", np.zeros(len(FEATURE_COLUMNS))))
    metrics["top_features"] = [FEATURE_COLUMNS[i] for i in np.argsort(imp)[::-1][:5]]

    plot_roc(y_te, p_x, p_l, auc_x, auc_l, fig_dir)
    plot_pr(y_te, p_x, p_l, ap_x, ap_l, fig_dir)
    plot_cm(cm, thr, fig_dir)
    if imp.any():
        plot_importance(FEATURE_COLUMNS, imp, fig_dir)

    # ---- serving bundle (local) ------------------------------------------------------------
    joblib.dump(best, models_dir / BUNDLE_MODEL)
    joblib.dump(lr, models_dir / BUNDLE_BASELINE)
    (models_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    serving_cfg = {
        "threshold": thr,
        "feature_columns": FEATURE_COLUMNS,
        "model_family": t["candidate"],
        "trained_at": metrics["trained_at"],
        "data_sha256": data_sha,
        "git_sha": metrics["git_sha"],
        "test_auc": float(auc_x),
    }
    write_json(serving_cfg, models_dir / "serving_config.json")
    reference = build_reference(X_tr, scores=p_x, n_rows=len(X_tr))
    write_json(reference, models_dir / "reference_stats.json")

    # ---- scored test set for SQL / Power BI ------------------------------------------------
    scores_path = Path(cfg["paths"]["scores_csv"])
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "row_id": test_df["row_id"].values,
        ID_COL: test_df[ID_COL].values,
        "age": X_te["age"].values,
        "RevolvingUtilizationOfUnsecuredLines": X_te["RevolvingUtilizationOfUnsecuredLines"].values,
        "actual_default": y_te.values,
        "default_probability": p_x,
        "risk_band": assign_risk_band(p_x, thr),
        "flagged_high_risk": pred,
    }).to_csv(scores_path, index=False)

    # ---- experiment tracking ---------------------------------------------------------------
    tracker.params({f"best_{k}": v for k, v in metrics["best_params"].items()})
    tracker.metrics({k: v for k, v in metrics.items()
                     if k not in ("confusion_matrix", "best_params", "n_rows_clean")
                     and isinstance(v, (int, float, list)) and not isinstance(v, bool)})
    tracker.artifacts_dir(fig_dir, "figures")
    for f in ("metrics.json", "serving_config.json", "reference_stats.json"):
        tracker.artifact(models_dir / f, "serving" if f != "metrics.json" else None)
    tracker.artifact(Path(cfg["paths"]["reports"]) / "validation" / "quality.json", "data_quality")
    tracker.artifact(Path(cfg["paths"]["reports"]) / "cleaning_report.json", "data_quality")
    model_uri = tracker.model(best, X_tr.head(200))

    run_info = {"run_id": tracker.run_id, "model_uri": model_uri, "test_auc": float(auc_x),
                "threshold": thr, "trained_at": metrics["trained_at"], "data_sha256": data_sha}
    write_json(run_info, models_dir / "run_info.json")

    print("\n" + "=" * 64)
    print("TEST-SET RESULTS (held-out)")
    print("=" * 64)
    print(f"{t['candidate']:>10} ROC-AUC     : {auc_x:.4f}   95% CI {ci_x[0]:.4f}-{ci_x[1]:.4f}")
    print(f"LogReg     ROC-AUC     : {auc_l:.4f}   95% CI {ci_l[0]:.4f}-{ci_l[1]:.4f}")
    print(f"Relative AUC lift      : {lift:.2f}%   95% CI {ci_lift[0]:.2f}%-{ci_lift[1]:.2f}%")
    print(f"PR-AUC                 : {ap_x:.4f}  (LogReg {ap_l:.4f}, base rate {y_te.mean():.4f})")
    print(f"At threshold {thr:.3f}: precision {metrics['precision']:.3f} | recall {metrics['recall']:.3f} | F1 {metrics['f1']:.3f}")
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min. Outputs: {models_dir.resolve()}")
    return metrics


def main():
    ap = argparse.ArgumentParser(description="Train, evaluate and log the credit risk model")
    ap.add_argument("--config", default=None)
    ap.add_argument("--smoke", action="store_true", help="synthetic data profile, outputs under .smoke/")
    ap.add_argument("--n-iter", type=int, default=None, help="override training.n_iter")
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()

    overrides = {"training": {"n_iter": args.n_iter}} if args.n_iter else None
    cfg = load_config(args.config, smoke=args.smoke, overrides=overrides)
    with Tracker(cfg, run_name="train", enabled=not args.no_mlflow) as tracker:
        train(cfg, tracker)


if __name__ == "__main__":
    main()
