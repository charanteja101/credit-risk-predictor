"""Stage 1: ingest -> clean -> validate -> transform -> store, stage by stage."""

import sqlite3

import pytest

from src.data import make_synthetic
from src.data_engineering.clean import run_clean
from src.data_engineering.ingest import run_ingest
from src.data_engineering.store import read_json, read_table, table_path, write_table
from src.data_engineering.transform import run_transform
from src.data_engineering.validate import DataValidationError, run_validate
from src.data_engineering.warehouse import run_store

from .helpers import make_cfg


@pytest.fixture(scope="module")
def de(tmp_path_factory):
    cfg = make_cfg(tmp_path_factory.mktemp("de"))
    run_ingest(cfg)
    run_clean(cfg)
    run_validate(cfg)
    run_transform(cfg)
    run_store(cfg)
    return cfg


def test_ingest_writes_bronze_with_versioned_manifest(de):
    manifest = read_json(de["paths"]["bronze"] / "manifest.json")
    assert len(manifest["data_sha256"]) == 64
    assert manifest["rows"] == de["synthetic_rows"]
    bronze = read_table(table_path(de["paths"]["bronze"], "borrowers", de))
    assert "borrower_id" in bronze.columns and not any(c.startswith("Unnamed") for c in bronze.columns)


def test_data_version_is_deterministic_and_content_based(tmp_path):
    a, b = make_cfg(tmp_path / "a"), make_cfg(tmp_path / "b")
    assert run_ingest(a)["data_sha256"] == run_ingest(b)["data_sha256"]
    c = make_cfg(tmp_path / "c", rows=5000)
    assert run_ingest(c)["data_sha256"] != run_ingest(a)["data_sha256"]


def test_ingest_fails_fast_when_source_columns_are_missing(tmp_path):
    cfg = make_cfg(tmp_path)
    cfg["synthetic"] = False
    csv = tmp_path / "bad.csv"
    make_synthetic(n=100).drop(columns=["age"]).to_csv(csv, index=False)
    cfg["paths"]["source_csv"] = csv
    with pytest.raises(DataValidationError):
        run_ingest(cfg)


def test_cleaning_report_accounts_for_every_dropped_row(de):
    r = read_json(de["paths"]["reports"] / "cleaning_report.json")
    assert r["rows_in"] - r["rows_out"] == r["rows_dropped"]
    assert r["rows_dropped"] == r["rows_invalid_age"] + r["rows_exact_duplicates"] + r["rows_collapsed_after_capping"]
    assert r["rows_with_placeholder_codes"] > 0  # the synthetic data contains 98 codes


def test_validation_report_written_and_clean(de):
    q = read_json(de["paths"]["reports"] / "validation" / "quality.json")
    assert q["ok"] and q["n_errors"] == 0 and q["n_checks"] >= 12


def test_validation_gate_blocks_corrupted_staging_data(de, tmp_path):
    cfg = make_cfg(tmp_path)
    run_ingest(cfg)
    run_clean(cfg)
    path = table_path(cfg["paths"]["staging"], "borrowers_clean", cfg)
    df = read_table(path)
    df.loc[:10, "age"] = 5
    write_table(df, path)
    with pytest.raises(DataValidationError):
        run_validate(cfg)


def test_silver_is_curated_with_bands_and_unique_sorted_ids(de):
    silver = read_table(table_path(de["paths"]["silver"], "borrowers_curated", de))
    assert silver["borrower_id"].is_unique and silver["borrower_id"].is_monotonic_increasing
    assert set(silver["age_band"]) <= {"1. Under 25", "2. 25-34", "3. 35-44", "4. 45-54", "5. 55-64", "6. 65+"}
    assert silver["utilisation_band"].notna().all()
    under25 = silver.loc[silver["age"] < 25, "age_band"]
    assert (under25 == "1. Under 25").all()


def test_warehouse_receives_the_silver_table_and_lineage(de):
    con = sqlite3.connect(de["paths"]["warehouse_db"])
    n = con.execute("SELECT COUNT(*) FROM borrowers_clean").fetchone()[0]
    sha = con.execute("SELECT DISTINCT _data_sha256 FROM borrowers_clean").fetchall()
    rate = con.execute("SELECT AVG(defaulted) FROM borrowers_clean").fetchone()[0]
    con.close()
    silver = read_table(table_path(de["paths"]["silver"], "borrowers_curated", de))
    assert n == len(silver)
    assert sha == [(read_json(de["paths"]["bronze"] / "manifest.json")["data_sha256"],)]
    assert abs(rate - silver["SeriousDlqin2yrs"].mean()) < 1e-9
