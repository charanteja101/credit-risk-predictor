"""Data validation: declarative checks with error / warning severity and a JSON report.

Two entry points:
* ``check_schema``  : the contract with the source (run at ingestion, fail fast)
* ``check_quality`` : quality gates on the cleaned data (run after cleaning, before anything is published)

Errors stop the pipeline (``DataValidationError``); warnings are recorded in the report only.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd

from ..data import CLIP_UPPER, ID_COL, LATE_COLS, RAW_FEATURES, TARGET
from .store import utcnow, write_json


class DataValidationError(Exception):
    """Raised when at least one error-severity check fails."""


@dataclass
class Check:
    name: str
    passed: bool
    severity: str  # "error" | "warn"
    detail: str = ""


@dataclass
class ValidationReport:
    stage: str
    checks: list = field(default_factory=list)

    def add(self, name, passed, detail="", severity="error"):
        self.checks.append(Check(name, bool(passed), severity, str(detail)))

    @property
    def errors(self):
        return [c for c in self.checks if not c.passed and c.severity == "error"]

    @property
    def warnings(self):
        return [c for c in self.checks if not c.passed and c.severity == "warn"]

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self):
        return {
            "stage": self.stage,
            "created_at": utcnow(),
            "ok": self.ok,
            "n_checks": len(self.checks),
            "n_errors": len(self.errors),
            "n_warnings": len(self.warnings),
            "checks": [asdict(c) for c in self.checks],
        }

    def save(self, path: Path) -> Path:
        return write_json(self.to_dict(), path)

    def raise_if_failed(self):
        if not self.ok:
            lines = "\n".join(f"  - {c.name}: {c.detail}" for c in self.errors)
            raise DataValidationError(f"{self.stage}: {len(self.errors)} check(s) failed\n{lines}")


def check_schema(df: pd.DataFrame) -> ValidationReport:
    """Source contract: required columns exist and are numeric."""
    r = ValidationReport("schema")
    required = RAW_FEATURES + [TARGET]
    missing = [c for c in required if c not in df.columns]
    r.add("required_columns_present", not missing, f"missing: {missing}" if missing else "all present")
    present = [c for c in required if c in df.columns]
    non_numeric = [c for c in present if not pd.api.types.is_numeric_dtype(df[c])]
    r.add("columns_numeric", not non_numeric, f"non-numeric: {non_numeric}" if non_numeric else "ok")
    r.add("not_empty", len(df) > 0, f"{len(df):,} rows")
    return r


def check_quality(df: pd.DataFrame, cfg: dict, cleaning_report: dict | None = None) -> ValidationReport:
    """Quality gates on the cleaned data."""
    v = cfg["validation"]
    r = ValidationReport("quality")

    r.add("min_row_count", len(df) >= v["min_rows"], f"{len(df):,} rows (minimum {v['min_rows']:,})")

    if cleaning_report is not None:
        drop = cleaning_report["rows_dropped_pct"]
        r.add("cleaning_drop_within_limit", drop <= v["max_cleaning_drop_pct"],
              f"cleaning removed {drop:.2f}% of raw rows (limit {v['max_cleaning_drop_pct']}%)")

    # target
    tgt = df[TARGET]
    r.add("target_not_null", tgt.notna().all(), f"{int(tgt.isna().sum())} nulls")
    r.add("target_binary", set(tgt.dropna().unique()) <= {0, 1}, f"values: {sorted(tgt.dropna().unique())[:5]}")
    lo, hi = v["default_rate_range"]
    rate = float(tgt.mean())
    r.add("default_rate_plausible", lo <= rate <= hi, f"default rate {rate:.2%} (expected {lo:.0%}-{hi:.0%})")

    # identity / duplicates
    if ID_COL in df.columns:
        r.add("borrower_id_unique", df[ID_COL].is_unique, f"{int(df[ID_COL].duplicated().sum())} duplicate ids")
    data_cols = [c for c in df.columns if c != ID_COL]
    dups = int(df.duplicated(subset=data_cols).sum())
    r.add("no_duplicate_rows", dups == 0, f"{dups} duplicate rows")

    # ranges
    age = df["age"]
    r.add("age_in_range", age.notna().all() and age.between(18, 100).all(),
          f"min {age.min()}, max {age.max()}")
    placeholders = int((df[LATE_COLS] >= 96).sum().sum())
    r.add("no_placeholder_codes_left", placeholders == 0, f"{placeholders} values of 96/98 remain")
    over = {c: float(df[c].max()) for c, cap in CLIP_UPPER.items() if df[c].max() > cap}
    r.add("outliers_capped", not over, f"above cap: {over}" if over else "ok")
    neg = [c for c in RAW_FEATURES if (df[c] < 0).any()]
    r.add("no_negative_values", not neg, f"negative values in: {neg}" if neg else "ok")

    # null rates
    limits = v["max_null_rate"]
    bad = {}
    for c in RAW_FEATURES:
        rate_c = float(df[c].isna().mean())
        if rate_c > limits.get(c, 0.0):
            bad[c] = round(rate_c, 4)
    r.add("null_rates_within_limits", not bad, f"over limit: {bad}" if bad else "ok")

    # informational
    r.add("income_missing_share_reasonable", df["MonthlyIncome"].isna().mean() < 0.25,
          f"{df['MonthlyIncome'].isna().mean():.1%} of MonthlyIncome missing", severity="warn")
    return r


def run_validate(cfg: dict) -> ValidationReport:
    """Pipeline stage: gate the staging table. Raises DataValidationError if any error check fails."""
    from .store import read_json, read_table, table_path

    staged = read_table(table_path(cfg["paths"]["staging"], "borrowers_clean", cfg))
    cleaning = read_json(Path(cfg["paths"]["reports"]) / "cleaning_report.json")
    report = check_quality(staged, cfg, cleaning)
    out = report.save(Path(cfg["paths"]["reports"]) / "validation" / "quality.json")
    n_e, n_w = len(report.errors), len(report.warnings)
    print(f"[validate] {len(report.checks)} checks | {n_e} errors | {n_w} warnings | report: {out}")
    report.raise_if_failed()
    return report
