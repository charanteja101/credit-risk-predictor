"""Transformation: validated staging data -> curated silver table.

Enforces final dtypes and adds the analytics columns (age band, utilisation band) that the
SQL queries and the Power BI measures already use, so they are defined once in the pipeline.
Model features are NOT built here; that is the first step of stage 2 (``src/features.py``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..data import ID_COL, TARGET
from .store import read_table, table_path, write_table

AGE_LABELS = ["1. Under 25", "2. 25-34", "3. 35-44", "4. 45-54", "5. 55-64", "6. 65+"]
UTIL_LABELS = ["1. Under 10%", "2. 10-30%", "3. 30-60%", "4. 60-100%", "5. Over limit (100%+)"]


def curate(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out[ID_COL] = out[ID_COL].astype("int64")
    for c in (TARGET, "late_code_flag", "age", "NumberOfOpenCreditLinesAndLoans", "NumberRealEstateLoansOrLines"):
        out[c] = out[c].astype("int64")
    out["age_band"] = pd.cut(
        out["age"], [-np.inf, 25, 35, 45, 55, 65, np.inf], right=False, labels=AGE_LABELS
    ).astype(str)
    out["utilisation_band"] = pd.cut(
        out["RevolvingUtilizationOfUnsecuredLines"], [-np.inf, 0.1, 0.3, 0.6, 1.0, np.inf],
        right=False, labels=UTIL_LABELS,
    ).astype(str)
    return out.sort_values(ID_COL).reset_index(drop=True)


def run_transform(cfg: dict) -> int:
    staged = read_table(table_path(cfg["paths"]["staging"], "borrowers_clean", cfg))
    silver = curate(staged)
    write_table(silver, table_path(cfg["paths"]["silver"], "borrowers_curated", cfg))
    print(f"[transform] silver written | {len(silver):,} rows, {silver.shape[1]} columns")
    return len(silver)
