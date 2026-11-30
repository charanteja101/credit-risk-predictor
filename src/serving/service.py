"""Scoring logic, independent of any web framework (so it is easy to unit-test)."""

from __future__ import annotations

import pandas as pd

from ..data import RAW_FEATURES, prepare_for_scoring
from ..risk import assign_risk_band
from .loader import ModelBundle


def score_frame(bundle: ModelBundle, df: pd.DataFrame) -> pd.DataFrame:
    """Return ``df`` with default_probability, risk_band and flagged_high_risk added."""
    X = prepare_for_scoring(df)
    prob = bundle.model.predict_proba(X[bundle.feature_columns])[:, 1]
    out = df.copy()
    out["default_probability"] = prob
    out["risk_band"] = assign_risk_band(prob, bundle.threshold)
    out["flagged_high_risk"] = (prob >= bundle.threshold).astype(int)
    return out


def predict_records(bundle: ModelBundle, records: list[dict]) -> list[dict]:
    """records: list of dicts keyed by the 10 RAW feature names (None / missing income allowed)."""
    # astype(float) turns None (unknown income / dependents) into NaN, even for a single record
    df = pd.DataFrame(records)[RAW_FEATURES].astype(float)
    scored = score_frame(bundle, df)
    return [
        {
            "default_probability": float(r.default_probability),
            "risk_band": str(r.risk_band),
            "flagged_high_risk": bool(r.flagged_high_risk),
        }
        for r in scored.itertuples(index=False)
    ]
