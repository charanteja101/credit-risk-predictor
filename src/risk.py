"""Risk-band assignment (kept dependency-light so the API image does not need matplotlib)."""

import numpy as np


def assign_risk_band(prob, threshold):
    """Low < threshold/2 <= Medium < threshold <= High. 'High' equals flagged_high_risk."""
    prob = np.asarray(prob, dtype=float)
    return np.where(prob >= threshold, "High", np.where(prob >= threshold / 2, "Medium", "Low"))
