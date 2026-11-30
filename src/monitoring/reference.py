"""Reference snapshot of the training distribution, and the Population Stability Index (PSI).

At training time we store, per feature, decile bin edges and the share of training rows in
each bin (NaN gets its own bin). Drift is later measured as PSI between that snapshot and
recent production data.  Common reading: PSI < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 major shift.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

N_BINS = 10
_EPS = 1e-4


def _bin_index(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Bin i holds edges[i-1] < v <= edges[i]; NaN goes to the last bin."""
    idx = np.searchsorted(edges, values, side="left")
    return np.where(np.isnan(values), len(edges) + 1, idx)


def _proportions(values: np.ndarray, edges: np.ndarray) -> list:
    idx = _bin_index(values, edges)
    counts = np.bincount(idx, minlength=len(edges) + 2).astype(float)
    return (counts / max(counts.sum(), 1.0)).tolist()


def describe_series(s: pd.Series) -> dict:
    v = s.to_numpy(dtype=float)
    clean = v[~np.isnan(v)]
    edges = np.unique(np.quantile(clean, np.linspace(0, 1, N_BINS + 1)[1:-1])) if len(clean) else np.array([])
    return {
        "edges": edges.tolist(),
        "proportions": _proportions(v, edges),
        "null_rate": float(np.isnan(v).mean()),
        "mean": float(np.nanmean(v)) if len(clean) else None,
        "std": float(np.nanstd(v)) if len(clean) else None,
    }


def build_reference(X: pd.DataFrame, scores: np.ndarray | None = None, n_rows: int | None = None) -> dict:
    ref = {"n_rows": int(n_rows if n_rows is not None else len(X)),
           "features": {c: describe_series(X[c]) for c in X.columns}}
    if scores is not None:
        ref["score"] = describe_series(pd.Series(np.asarray(scores, dtype=float)))
    return ref


def psi(ref_entry: dict, values) -> float:
    """PSI of a current sample against one reference entry."""
    v = np.asarray(values, dtype=float)
    edges = np.asarray(ref_entry["edges"], dtype=float)
    expected = np.clip(np.asarray(ref_entry["proportions"], dtype=float), _EPS, None)
    actual = np.clip(np.asarray(_proportions(v, edges), dtype=float), _EPS, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))
