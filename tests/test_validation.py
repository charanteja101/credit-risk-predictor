"""Data-validation gates: each rule must catch the corruption it exists for."""

import numpy as np
import pytest

from src.data import clean, make_synthetic
from src.data_engineering.validate import DataValidationError, check_quality, check_schema

from .helpers import make_cfg


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    return make_cfg(tmp_path_factory.mktemp("v"))


@pytest.fixture()
def good(cfg):
    return clean(make_synthetic(n=3000))


def failed(report):
    return {c.name for c in report.errors}


def test_clean_synthetic_data_passes_all_gates(cfg, good):
    report = check_quality(good, cfg)
    assert report.ok, failed(report)
    report.raise_if_failed()  # must not raise


def test_schema_check_reports_missing_and_non_numeric_columns():
    raw = make_synthetic(n=200)
    assert check_schema(raw).ok
    bad = raw.drop(columns=["age"])
    assert "required_columns_present" in failed(check_schema(bad))
    bad = raw.copy()
    bad["DebtRatio"] = "n/a"
    assert "columns_numeric" in failed(check_schema(bad))


def test_quality_gate_catches_each_kind_of_corruption(cfg, good):
    d = good.copy()
    d.loc[0, "age"] = 12
    assert "age_in_range" in failed(check_quality(d, cfg))

    d = good.copy()
    d.loc[0, "SeriousDlqin2yrs"] = 2
    assert "target_binary" in failed(check_quality(d, cfg))

    d = good.copy()
    d.loc[0, "NumberOfTimes90DaysLate"] = 98
    assert "no_placeholder_codes_left" in failed(check_quality(d, cfg))

    d = good.copy()
    d.loc[0, "DebtRatio"] = 50
    assert "outliers_capped" in failed(check_quality(d, cfg))

    d = good.copy()
    d.loc[0, "DebtRatio"] = -1
    assert "no_negative_values" in failed(check_quality(d, cfg))

    d = good.copy()
    d["age"] = d["age"].astype(float)
    d.loc[:50, "age"] = np.nan
    assert "age_in_range" in failed(check_quality(d, cfg))

    d = good.copy()
    d["RevolvingUtilizationOfUnsecuredLines"] = d["RevolvingUtilizationOfUnsecuredLines"].astype(float)
    d.loc[:400, "RevolvingUtilizationOfUnsecuredLines"] = np.nan
    assert "null_rates_within_limits" in failed(check_quality(d, cfg))

    d = good.copy()
    d.loc[1, "borrower_id"] = d.loc[0, "borrower_id"]
    assert "borrower_id_unique" in failed(check_quality(d, cfg))

    d = good.iloc[:100]
    assert "min_row_count" in failed(check_quality(d, cfg))


def test_default_rate_band_and_cleaning_drop_limit(cfg, good):
    d = good.copy()
    d["SeriousDlqin2yrs"] = 1
    assert "default_rate_plausible" in failed(check_quality(d, cfg))
    report = check_quality(good, cfg, {"rows_dropped_pct": 40.0})
    assert "cleaning_drop_within_limit" in failed(report)


def test_raise_if_failed_lists_the_failing_checks(cfg, good):
    d = good.copy()
    d.loc[0, "age"] = 12
    with pytest.raises(DataValidationError):
        check_quality(d, cfg).raise_if_failed()
