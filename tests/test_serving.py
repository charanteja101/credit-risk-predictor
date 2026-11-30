"""Scoring service (framework-free logic used by the API and the Streamlit app)."""

import pytest

from src.data import RAW_FEATURES
from src.serving.loader import load_bundle
from src.serving.service import predict_records, score_frame

BORROWER = {
    "RevolvingUtilizationOfUnsecuredLines": 0.3, "age": 45, "NumberOfTime30-59DaysPastDueNotWorse": 0,
    "DebtRatio": 0.35, "MonthlyIncome": 5400.0, "NumberOfOpenCreditLinesAndLoans": 8,
    "NumberOfTimes90DaysLate": 0, "NumberRealEstateLoansOrLines": 1,
    "NumberOfTime60-89DaysPastDueNotWorse": 0, "NumberOfDependents": 1.0,
}


@pytest.fixture(scope="module")
def bundle(smoke_run):
    cfg, _ = smoke_run
    return load_bundle(models_dir=cfg["paths"]["models"])


def test_bundle_loads_with_threshold_and_version(bundle):
    assert 0 < bundle.threshold < 1
    assert bundle.version.startswith("local@") and len(bundle.feature_columns) == 17


def test_single_prediction_shape_and_range(bundle):
    (p,) = predict_records(bundle, [BORROWER])
    assert 0.0 <= p["default_probability"] <= 1.0
    assert p["risk_band"] in {"Low", "Medium", "High"}
    assert p["flagged_high_risk"] == (p["default_probability"] >= bundle.threshold)


def test_unknown_income_and_dependents_are_handled_even_for_a_single_record(bundle):
    rec = {**BORROWER, "MonthlyIncome": None, "NumberOfDependents": None}
    (p,) = predict_records(bundle, [rec])
    assert 0.0 <= p["default_probability"] <= 1.0


def test_placeholder_codes_and_outliers_do_not_break_scoring(bundle):
    rec = {**BORROWER, "NumberOfTimes90DaysLate": 98, "NumberOfTime30-59DaysPastDueNotWorse": 98,
           "NumberOfTime60-89DaysPastDueNotWorse": 98, "DebtRatio": 99999.0, "MonthlyIncome": 9e9}
    (p,) = predict_records(bundle, [rec])
    assert 0.0 <= p["default_probability"] <= 1.0


def test_riskier_borrower_scores_higher_and_batch_matches_single(bundle):
    risky = {**BORROWER, "RevolvingUtilizationOfUnsecuredLines": 1.8, "NumberOfTimes90DaysLate": 4,
             "NumberOfTime60-89DaysPastDueNotWorse": 3, "NumberOfTime30-59DaysPastDueNotWorse": 3}
    safe = {**BORROWER, "RevolvingUtilizationOfUnsecuredLines": 0.02}
    both = predict_records(bundle, [safe, risky])
    assert both[1]["default_probability"] > both[0]["default_probability"]
    assert both[0] == predict_records(bundle, [safe])[0]


def test_score_frame_keeps_input_columns_and_requires_raw_features(bundle):
    import pandas as pd

    df = pd.DataFrame([BORROWER])
    out = score_frame(bundle, df)
    assert set(RAW_FEATURES) <= set(out.columns) and "default_probability" in out
    with pytest.raises(ValueError):
        score_frame(bundle, df.drop(columns=["age"]))


def test_missing_model_gives_an_actionable_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_bundle(models_dir=tmp_path)
