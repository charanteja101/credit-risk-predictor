"""Storage layer: tables on disk (parquet/csv), JSON manifests and the SQLite warehouse."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

# snake_case names used in the warehouse (same convention as sql/load_sqlite.py)
WAREHOUSE_COLUMNS = {
    "borrower_id": "borrower_id",
    "SeriousDlqin2yrs": "defaulted",
    "RevolvingUtilizationOfUnsecuredLines": "revolving_utilization",
    "age": "age",
    "NumberOfTime30-59DaysPastDueNotWorse": "past_due_30_59",
    "DebtRatio": "debt_ratio",
    "MonthlyIncome": "monthly_income",
    "NumberOfOpenCreditLinesAndLoans": "open_credit_lines",
    "NumberOfTimes90DaysLate": "times_90_late",
    "NumberRealEstateLoansOrLines": "real_estate_loans",
    "NumberOfTime60-89DaysPastDueNotWorse": "past_due_60_89",
    "NumberOfDependents": "dependents",
    "late_code_flag": "late_code_flag",
    "age_band": "age_band",
    "utilisation_band": "utilisation_band",
}

WAREHOUSE_DDL = """
CREATE TABLE IF NOT EXISTS borrowers_clean (
    borrower_id INTEGER PRIMARY KEY, defaulted INTEGER NOT NULL,
    revolving_utilization REAL, age INTEGER, past_due_30_59 REAL, debt_ratio REAL,
    monthly_income REAL, open_credit_lines INTEGER, times_90_late REAL,
    real_estate_loans INTEGER, past_due_60_89 REAL, dependents REAL,
    late_code_flag INTEGER, age_band TEXT, utilisation_band TEXT,
    _data_sha256 TEXT, _loaded_at TEXT
);
CREATE TABLE IF NOT EXISTS pipeline_runs (
    run_id TEXT, stage TEXT, status TEXT, started_at TEXT, duration_s REAL, detail TEXT
);
"""


def fmt(cfg) -> str:
    return cfg["storage"]["format"]


def table_path(directory: Path, name: str, cfg) -> Path:
    return Path(directory) / f"{name}.{fmt(cfg)}"


def write_table(df: pd.DataFrame, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".parquet":
        df.to_parquet(path, index=False)
    elif path.suffix == ".csv":
        df.to_csv(path, index=False)
    else:
        raise ValueError(f"Unsupported table format: {path.suffix}")
    return path


def read_table(path: Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run the earlier pipeline stages first (see Makefile).")
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def write_json(obj, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_json_default))
    return path


def read_json(path: Path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run the earlier pipeline stages first (see Makefile).")
    return json.loads(path.read_text())


def _json_default(o):
    if hasattr(o, "item"):
        return o.item()
    if isinstance(o, (Path, datetime)):
        return str(o)
    raise TypeError(f"Cannot serialise {type(o)}")


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_warehouse(df: pd.DataFrame, db_path: Path, data_sha256: str) -> int:
    """Replace ``borrowers_clean`` in the SQLite warehouse with the curated silver table.

    The raw ``borrowers`` and ``model_scores`` tables from sql/load_sqlite.py are left alone.
    """
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    out = df.rename(columns=WAREHOUSE_COLUMNS)[list(WAREHOUSE_COLUMNS.values())].copy()
    out["_data_sha256"] = data_sha256
    out["_loaded_at"] = utcnow()
    con = sqlite3.connect(db_path)
    try:
        con.executescript("DROP TABLE IF EXISTS borrowers_clean;" + WAREHOUSE_DDL)
        out.to_sql("borrowers_clean", con, if_exists="append", index=False)
        con.commit()
    finally:
        con.close()
    return len(out)


def log_pipeline_run(db_path: Path, run_id: str, stage: str, status: str, started_at: str,
                     duration_s: float, detail: str = "") -> None:
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path)
    try:
        con.executescript(WAREHOUSE_DDL)
        con.execute("INSERT INTO pipeline_runs VALUES (?,?,?,?,?,?)",
                    (run_id, stage, status, started_at, round(duration_s, 3), detail[:500]))
        con.commit()
    finally:
        con.close()
