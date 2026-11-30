"""Stage 2, step 1: feature engineering. Silver (curated) -> gold feature table.

Reuses ``src.data.engineer`` (the 17 model features), so training and scoring share one
definition. The gold table keeps ``row_id`` (position in the cleaned data, used by the SQL
and dashboard exports) and ``borrower_id`` next to the features and the target.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .data import FEATURE_COLUMNS, ID_COL, TARGET, engineer
from .data_engineering.ingest import load_manifest, sha256_frame
from .data_engineering.store import read_table, table_path, utcnow, write_json, write_table

KEY_COLS = ["row_id", ID_COL]
GOLD_COLUMNS = KEY_COLS + FEATURE_COLUMNS + [TARGET]


def build_features(silver: pd.DataFrame) -> pd.DataFrame:
    X, y = engineer(silver)
    gold = X.copy()
    gold.insert(0, ID_COL, silver[ID_COL].values)
    gold.insert(0, "row_id", silver.index.values)
    gold[TARGET] = y.values
    return gold[GOLD_COLUMNS]


def run_features(cfg: dict) -> dict:
    silver = read_table(table_path(cfg["paths"]["silver"], "borrowers_curated", cfg))
    gold = build_features(silver)
    gold_dir = Path(cfg["paths"]["gold"])
    write_table(gold, table_path(gold_dir, "features", cfg))
    manifest = {
        "created_at": utcnow(),
        "data_sha256": load_manifest(cfg)["data_sha256"],
        "features_sha256": sha256_frame(gold[FEATURE_COLUMNS + [TARGET]]),
        "n_rows": int(len(gold)),
        "feature_columns": FEATURE_COLUMNS,
        "target": TARGET,
        "default_rate": float(gold[TARGET].mean()),
    }
    write_json(manifest, gold_dir / "feature_manifest.json")
    print(f"[features] gold written | {len(gold):,} rows x {len(FEATURE_COLUMNS)} features")
    return manifest
