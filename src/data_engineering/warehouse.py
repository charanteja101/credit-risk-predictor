"""Storage stage: publish the curated silver table to the SQLite warehouse."""

from __future__ import annotations

from .ingest import load_manifest
from .store import load_warehouse, read_table, table_path


def run_store(cfg: dict) -> int:
    silver = read_table(table_path(cfg["paths"]["silver"], "borrowers_curated", cfg))
    sha = load_manifest(cfg)["data_sha256"]
    n = load_warehouse(silver, cfg["paths"]["warehouse_db"], sha)
    print(f"[store] {n:,} rows -> {cfg['paths']['warehouse_db']} (table borrowers_clean)")
    return n
