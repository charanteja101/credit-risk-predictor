"""Scoring used by ``app.py`` (Streamlit) and available as a library call.

    from src.predict import score
    scored = score(df)   # df has the 10 raw columns of cs-training.csv

The model comes from the local bundle in ``models/`` by default, or from the MLflow registry
if ``MODEL_URI`` is set (e.g. ``models:/credit-risk-model@champion``).
Run commands from the repository root so ``import src...`` works.
"""

from __future__ import annotations

from functools import lru_cache

import pandas as pd

from .serving.loader import MODELS_DIR, ModelBundle, load_bundle  # noqa: F401  (MODELS_DIR re-exported)
from .serving.service import score_frame


@lru_cache(maxsize=1)
def get_bundle() -> ModelBundle:
    return load_bundle()


def score(df: pd.DataFrame) -> pd.DataFrame:
    """Return ``df`` with default_probability, risk_band and flagged_high_risk added."""
    return score_frame(get_bundle(), df)
