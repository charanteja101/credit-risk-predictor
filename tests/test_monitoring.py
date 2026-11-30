"""Drift detection, prediction logging, performance check and the registry promotion gate."""

import numpy as np
import pandas as pd
import pytest

from src.data import RAW_FEATURES, make_synthetic, prepare_for_scoring
from src.mlops.registry import should_promote
from src.monitoring.drift import compute_drift, run_drift
from src.monitoring.logger import log_predictions, read_prediction_log
from src.monitoring.performance import compute_performance
from src.monitoring.reference import build_reference, psi

from .helpers import make_cfg


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    return make_cfg(tmp_path_factory.mktemp("m"))


@pytest.fixture(scope="module")
def raw_batches():
    base = make_synthetic(n=6000, seed=1)[RAW_FEATURES]
    same = make_synthetic(n=3000, seed=2)[RAW_FEATURES]
    return base, same


def test_psi_is_near_zero_for_the_same_distribution_and_large_for_a_shift():
    rng = np.random.default_rng(0)
    ref = build_reference(pd.DataFrame({"x": rng.normal(0, 1, 20000)}))["features"]["x"]
    assert psi(ref, rng.normal(0, 1, 5000)) < 0.02
    assert psi(ref, rng.normal(1.5, 1, 5000)) > 0.25


def test_psi_handles_binary_constant_and_missing_values():
    rng = np.random.default_rng(0)
    flag = pd.Series(rng.integers(0, 2, 5000)).astype(float)
    ref = build_reference(pd.DataFrame({"f": flag, "c": 1.0, "m": np.where(rng.random(5000) < 0.2, np.nan, 5.0)}))["features"]
    assert psi(ref["f"], flag.sample(2000, random_state=1)) < 0.02
    assert psi(ref["f"], np.ones(2000)) > 0.25          # binary flag collapsed to all ones
    assert psi(ref["c"], np.ones(100)) < 0.01           # constant column stays stable
    assert psi(ref["m"], np.full(2000, np.nan)) > 0.25  # income suddenly always missing


def test_drift_report_is_ok_on_same_data_and_alerts_on_shifted_inputs(cfg, raw_batches):
    base, same = raw_batches
    ref = build_reference(prepare_for_scoring(base))
    ok = compute_drift(ref, prepare_for_scoring(same), cfg)
    assert ok["summary"]["overall"] == "ok" and not ok["summary"]["retrain_recommended"]

    shifted = same.copy()
    shifted["RevolvingUtilizationOfUnsecuredLines"] = (shifted["RevolvingUtilizationOfUnsecuredLines"] * 0.2 + 1.2)
    shifted["age"] = (shifted["age"] * 0.5).clip(lower=18)
    bad = compute_drift(ref, prepare_for_scoring(shifted), cfg)
    assert bad["summary"]["overall"] == "alert" and bad["summary"]["retrain_recommended"]
    assert "RevolvingUtilizationOfUnsecuredLines" in bad["summary"]["drifted_features"]


def test_score_drift_alone_triggers_retraining_recommendation(cfg, raw_batches):
    base, same = raw_batches
    ref = build_reference(prepare_for_scoring(base), scores=np.random.default_rng(0).beta(1, 14, 6000))
    X = prepare_for_scoring(same)
    out = compute_drift(ref, X, cfg, scores=np.random.default_rng(1).beta(4, 6, len(X)))
    assert out["score"]["status"] == "alert" and out["summary"]["retrain_recommended"]


def test_too_little_traffic_is_reported_not_alerted(cfg, raw_batches):
    base, same = raw_batches
    ref = build_reference(prepare_for_scoring(base))
    out = compute_drift(ref, prepare_for_scoring(same.head(20)), cfg)
    assert out["summary"]["overall"] == "insufficient_data" and not out["summary"]["retrain_recommended"]


def test_prediction_log_roundtrip_and_drift_run_from_the_log(smoke_run, tmp_path):
    cfg, _ = smoke_run
    cfg = {**cfg, "paths": {**cfg["paths"], "prediction_log": tmp_path / "p.jsonl", "reports": tmp_path / "rep"}}
    raw = make_synthetic(n=800, seed=7)[RAW_FEATURES]
    recs = raw.to_dict("records")
    preds = [{"default_probability": 0.05, "risk_band": "Low", "flagged_high_risk": False}] * len(recs)
    log_predictions(cfg["paths"]["prediction_log"], "req1", "v1", recs[:400], preds[:400],
                    [f"b{i}" for i in range(400)])
    log_predictions(cfg["paths"]["prediction_log"], "req2", "v1", recs[400:], preds[400:])
    df = read_prediction_log(cfg["paths"]["prediction_log"])
    assert len(df) == 800 and set(RAW_FEATURES) <= set(df.columns)
    assert df["reference_id"].iloc[0] == "b0" and df["reference_id"].iloc[-1] is None or pd.isna(df["reference_id"].iloc[-1])
    report = run_drift(cfg)
    assert report["summary"]["overall"] in {"ok", "warn", "alert"} and report["n_current_rows"] == 800
    assert (cfg["paths"]["reports"] / "monitoring" / "latest.json").exists()


def test_performance_check_flags_a_model_that_stopped_working(cfg):
    rng = np.random.default_rng(0)
    n = 2000
    y = (rng.random(n) < 0.1).astype(int)
    good = np.clip(y * 0.5 + rng.random(n) * 0.5, 0, 1)
    labels = pd.DataFrame({"reference_id": [f"b{i}" for i in range(n)], "actual_default": y})

    def preds(score):
        return pd.DataFrame({"reference_id": labels["reference_id"], "default_probability": score,
                             "flagged_high_risk": (score >= 0.7).astype(int)})

    ok = compute_performance(preds(good), labels, baseline_auc=0.85, cfg=cfg)
    assert ok["status"] == "ok" and ok["roc_auc"] > 0.85
    broken = compute_performance(preds(rng.random(n)), labels, baseline_auc=0.85, cfg=cfg)
    assert broken["status"] == "alert" and broken["auc_drop"] > 0.03
    few = compute_performance(preds(good).head(10), labels, baseline_auc=0.85, cfg=cfg)
    assert few["status"] == "insufficient_data"


def test_promotion_gate_logic():
    assert should_promote(0.86, None, -0.002)[0]                 # first model becomes champion
    assert should_promote(0.870, 0.866, -0.002)[0]               # better
    assert should_promote(0.865, 0.866, -0.002)[0]               # slightly worse, within tolerance
    assert not should_promote(0.850, 0.866, -0.002)[0]           # clearly worse: stays challenger
    assert not should_promote(None, 0.866, -0.002)[0]
