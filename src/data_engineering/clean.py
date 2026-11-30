"""Cleaning: bronze -> staging, with a per-rule report of what was changed.

The cleaning rules themselves live in ``src/data.py`` (``clean``), the same module used
at training time, so there is exactly one definition of "clean".
"""

from __future__ import annotations

from pathlib import Path

from ..data import CLIP_UPPER, ID_COL, LATE_COLS, TARGET, clean
from .ingest import load_manifest
from .store import read_table, table_path, utcnow, write_json, write_table


def run_clean(cfg: dict) -> dict:
    bronze = read_table(table_path(cfg["paths"]["bronze"], "borrowers", cfg))
    n_in = len(bronze)

    valid_age = bronze[bronze["age"].between(18, 100)]
    invalid_age = int(len(bronze) - len(valid_age))
    key = [c for c in valid_age.columns if c != ID_COL]
    exact_duplicates = int(valid_age.duplicated(subset=key).sum())
    placeholder_rows = int((bronze[LATE_COLS] >= 96).any(axis=1).sum())
    capped = {c: int((bronze[c] > cap).sum()) for c, cap in CLIP_UPPER.items()}

    staged = clean(bronze)
    n_out = len(staged)
    removed = n_in - n_out

    report = {
        "created_at": utcnow(),
        "data_sha256": load_manifest(cfg)["data_sha256"],
        "rows_in": n_in,
        "rows_out": n_out,
        "rows_dropped": removed,
        "rows_dropped_pct": round(100 * removed / n_in, 4),
        "rows_invalid_age": invalid_age,
        "rows_exact_duplicates": exact_duplicates,
        # rows that only became identical after outliers were capped / placeholder codes neutralised
        "rows_collapsed_after_capping": removed - invalid_age - exact_duplicates,
        "rows_with_placeholder_codes": placeholder_rows,
        "values_capped_per_column": capped,
        "target_default_rate": float(staged[TARGET].mean()),
    }
    write_table(staged, table_path(cfg["paths"]["staging"], "borrowers_clean", cfg))
    write_json(report, Path(cfg["paths"]["reports"]) / "cleaning_report.json")
    print(f"[clean] staging written | dropped {removed:,} rows ({report['rows_dropped_pct']:.2f}%)")
    return report
