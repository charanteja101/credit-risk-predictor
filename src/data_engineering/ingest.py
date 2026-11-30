"""Ingestion: read the source, enforce the schema contract, snapshot it to the bronze layer.

The bronze table is the untouched raw data (only the id column is normalised) plus a manifest
holding the SHA-256 of the source. That hash is the *data version*: it is carried through
every later layer and logged with every model, so any model can be traced to its data.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from ..data import ID_COL, make_synthetic
from .store import read_json, table_path, utcnow, write_json, write_table
from .validate import check_schema


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def sha256_frame(df: pd.DataFrame) -> str:
    return hashlib.sha256(pd.util.hash_pandas_object(df, index=False).values.tobytes()).hexdigest()


def run_ingest(cfg: dict) -> dict:
    if cfg.get("synthetic"):
        df = make_synthetic(n=cfg.get("synthetic_rows", 20000), seed=cfg["seed"])
        source, sha = "synthetic", sha256_frame(df)
        print(f"[ingest] SYNTHETIC data ({len(df):,} rows): smoke test only, results are meaningless")
    else:
        src = Path(cfg["paths"]["source_csv"])
        if not src.exists():
            raise FileNotFoundError(
                f"{src} not found. Download cs-training.csv (see data/README.md) or run with --smoke."
            )
        df = pd.read_csv(src)
        source, sha = str(src), sha256_file(src)
        print(f"[ingest] read {src.name}: {len(df):,} rows x {df.shape[1]} columns")

    # normalise the unnamed index column to a proper id *before* the schema check
    unnamed = [c for c in df.columns if str(c).startswith("Unnamed")]
    if unnamed and ID_COL not in df.columns:
        df = df.rename(columns={unnamed[0]: ID_COL})
    if ID_COL not in df.columns:
        df.insert(0, ID_COL, range(1, len(df) + 1))

    report = check_schema(df)
    report.save(Path(cfg["paths"]["reports"]) / "validation" / "schema.json")
    report.raise_if_failed()

    bronze = Path(cfg["paths"]["bronze"])
    write_table(df, table_path(bronze, "borrowers", cfg))
    manifest = {
        "source": source,
        "data_sha256": sha,
        "rows": int(len(df)),
        "columns": list(df.columns),
        "ingested_at": utcnow(),
    }
    write_json(manifest, bronze / "manifest.json")
    print(f"[ingest] bronze written | data version {sha[:12]}")
    return manifest


def load_manifest(cfg: dict) -> dict:
    return read_json(Path(cfg["paths"]["bronze"]) / "manifest.json")
