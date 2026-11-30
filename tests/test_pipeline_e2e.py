"""Stage 2 and the full chain: the pipeline runs end to end and its outputs are consistent."""

import json

import numpy as np
import pandas as pd

from src.data import FEATURE_COLUMNS, RAW_FEATURES, TARGET, prepare_for_scoring
from src.data_engineering.store import read_json, read_table, table_path
from src.pipelines.run_pipeline import ORDER
from src.serving.loader import load_bundle


def test_every_stage_succeeds_and_is_reported(smoke_run):
    cfg, report = smoke_run
    assert report["status"] == "success"
    assert [s["stage"] for s in report["stages"]] == ORDER
    assert all(s["status"] == "success" for s in report["stages"])
    assert (cfg["paths"]["reports"] / f"pipeline_run_{report['run_id']}.json").exists()


def test_split_is_stratified_disjoint_and_complete(smoke_run):
    cfg, _ = smoke_run
    gold = read_table(table_path(cfg["paths"]["gold"], "features", cfg))
    tr = read_table(table_path(cfg["paths"]["gold"], "train", cfg))
    te = read_table(table_path(cfg["paths"]["gold"], "test", cfg))
    assert set(tr["row_id"]).isdisjoint(te["row_id"])
    assert len(tr) + len(te) == len(gold)
    assert abs(tr[TARGET].mean() - te[TARGET].mean()) < 0.01  # stratified
    assert list(tr.columns) == ["row_id", "borrower_id"] + FEATURE_COLUMNS + [TARGET]


def test_training_and_serving_features_are_identical(smoke_run):
    """RAW borrower rows pushed through the serving path must give exactly the gold training features.

    Uses the bronze (raw) table, which is what the API receives, so this also covers the placeholder-code flag.
    """
    cfg, _ = smoke_run
    bronze = read_table(table_path(cfg["paths"]["bronze"], "borrowers", cfg))
    gold = read_table(table_path(cfg["paths"]["gold"], "features", cfg))
    raw = bronze.set_index("borrower_id").loc[gold["borrower_id"]]
    served = prepare_for_scoring(raw[RAW_FEATURES].reset_index(drop=True))
    pd.testing.assert_frame_equal(gold[FEATURE_COLUMNS].reset_index(drop=True), served, check_dtype=False)


def test_serving_bundle_files_and_metadata(smoke_run):
    cfg, _ = smoke_run
    m = cfg["paths"]["models"]
    for f in ("xgb_credit_risk.joblib", "logreg_baseline.joblib", "metrics.json", "serving_config.json",
              "reference_stats.json", "run_info.json"):
        assert (m / f).exists(), f
    meta = read_json(m / "serving_config.json")
    manifest = read_json(cfg["paths"]["bronze"] / "manifest.json")
    assert meta["data_sha256"] == manifest["data_sha256"]  # model is traceable to its data version
    assert 0 < meta["threshold"] < 1 and meta["feature_columns"] == FEATURE_COLUMNS
    ref = read_json(m / "reference_stats.json")
    assert set(ref["features"]) == set(FEATURE_COLUMNS) and "score" in ref


def test_scored_test_csv_matches_a_fresh_scoring_of_the_test_set(smoke_run):
    cfg, _ = smoke_run
    scores = pd.read_csv(cfg["paths"]["scores_csv"])
    te = read_table(table_path(cfg["paths"]["gold"], "test", cfg))
    assert {"row_id", "borrower_id", "actual_default", "default_probability", "risk_band", "flagged_high_risk"} <= set(scores)
    bundle = load_bundle(models_dir=cfg["paths"]["models"])
    fresh = bundle.model.predict_proba(te[FEATURE_COLUMNS])[:, 1]
    np.testing.assert_allclose(scores["default_probability"].values, fresh)
    assert (scores["flagged_high_risk"] == (scores["risk_band"] == "High").astype(int)).all()


def test_metrics_json_keeps_the_schema_the_streamlit_app_reads(smoke_run):
    cfg, _ = smoke_run
    m = json.loads((cfg["paths"]["models"] / "metrics.json").read_text())
    for key in ("n_test", "default_rate", "xgb_test_auc", "xgb_test_auc_95ci", "lr_test_auc", "lr_test_auc_95ci",
                "xgb_test_pr_auc", "lr_test_pr_auc", "auc_lift_pct", "auc_lift_pct_95ci", "threshold",
                "precision", "recall", "f1", "accuracy", "majority_class_accuracy", "confusion_matrix"):
        assert key in m, key


def test_pipeline_stops_at_a_failed_stage(tmp_path):
    from src.pipelines.run_pipeline import run_pipeline

    from .helpers import make_cfg

    cfg = make_cfg(tmp_path)
    report = run_pipeline(cfg, ["clean", "validate"], use_mlflow=False)  # clean before ingest -> no bronze
    assert report["status"] == "failed"
    assert [s["stage"] for s in report["stages"]] == ["clean"]  # validate never ran
