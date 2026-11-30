"""HTTP layer. Skipped automatically when fastapi / httpx are not installed (they are in CI and Docker)."""

import importlib

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("pydantic")
pytest.importorskip("prometheus_client")

from fastapi.testclient import TestClient  # noqa: E402

PAYLOAD = {"revolving_utilization": 0.3, "age": 45, "past_due_30_59": 0, "debt_ratio": 0.35,
           "monthly_income": 5400, "open_credit_lines": 8, "times_90_late": 0,
           "real_estate_loans": 1, "past_due_60_89": 0, "dependents": 1}


@pytest.fixture()
def client(smoke_run, tmp_path):
    import os

    cfg, _ = smoke_run
    os.environ["MODELS_DIR"] = str(cfg["paths"]["models"])
    os.environ["PREDICTION_LOG"] = str(tmp_path / "pred.jsonl")
    for k in ("API_KEY", "ADMIN_API_KEY", "MODEL_URI"):
        os.environ.pop(k, None)
    from src.serving import api

    importlib.reload(api)
    with TestClient(api.app) as c:
        c.log_path = tmp_path / "pred.jsonl"
        yield c


def test_health_ready_and_model_info(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/ready").status_code == 200
    info = client.get("/model/info").json()
    assert info["n_features"] == 17 and 0 < info["threshold"] < 1


def test_predict_accepts_snake_case_and_original_column_names(client):
    r = client.post("/predict", json=PAYLOAD)
    assert r.status_code == 200, r.text
    body = r.json()
    assert 0 <= body["default_probability"] <= 1 and body["risk_band"] in {"Low", "Medium", "High"}
    original = {"RevolvingUtilizationOfUnsecuredLines": 0.3, "age": 45, "NumberOfTime30-59DaysPastDueNotWorse": 0,
                "DebtRatio": 0.35, "MonthlyIncome": 5400, "NumberOfOpenCreditLinesAndLoans": 8,
                "NumberOfTimes90DaysLate": 0, "NumberRealEstateLoansOrLines": 1,
                "NumberOfTime60-89DaysPastDueNotWorse": 0, "NumberOfDependents": 1}
    assert client.post("/predict", json=original).json()["default_probability"] == body["default_probability"]


def test_unknown_income_is_allowed(client):
    r = client.post("/predict", json={**PAYLOAD, "monthly_income": None, "dependents": None})
    assert r.status_code == 200


@pytest.mark.parametrize("bad", [{"age": 12}, {"age": 150}, {"debt_ratio": -1}, {"past_due_30_59": 500}, {"surprise": 1}])
def test_invalid_input_is_rejected_with_422(client, bad):
    assert client.post("/predict", json={**PAYLOAD, **bad}).status_code == 422


def test_missing_required_field_is_422(client):
    payload = {k: v for k, v in PAYLOAD.items() if k != "age"}
    assert client.post("/predict", json=payload).status_code == 422


def test_batch_and_size_limit(client):
    r = client.post("/predict/batch", json={"borrowers": [PAYLOAD, {**PAYLOAD, "age": 30}]})
    assert r.status_code == 200 and len(r.json()["predictions"]) == 2
    assert client.post("/predict/batch", json={"borrowers": []}).status_code == 422
    big = {"borrowers": [PAYLOAD] * 1001}
    assert client.post("/predict/batch", json=big).status_code == 413


def test_predictions_are_logged_with_reference_id_for_monitoring(client):
    client.post("/predict", json={**PAYLOAD, "reference_id": "loan-42"})
    from src.monitoring.logger import read_prediction_log

    df = read_prediction_log(client.log_path)
    assert len(df) == 1 and df["reference_id"].iloc[0] == "loan-42" and df["age"].iloc[0] == 45


def test_prometheus_metrics_exposed(client):
    client.post("/predict", json=PAYLOAD)
    text = client.get("/metrics").text
    assert "crp_predictions_total" in text and "crp_request_latency_seconds" in text


def test_api_key_is_enforced_only_when_configured(client):
    import os

    os.environ["API_KEY"] = "s3cret"
    try:
        assert client.post("/predict", json=PAYLOAD).status_code == 401
        assert client.post("/predict", json=PAYLOAD, headers={"X-API-Key": "s3cret"}).status_code == 200
        assert client.get("/health").status_code == 200  # probes stay open
    finally:
        os.environ.pop("API_KEY")


def test_reload_is_disabled_without_admin_key_and_works_with_it(client):
    import os

    assert client.post("/model/reload").status_code == 403
    os.environ["ADMIN_API_KEY"] = "adm"
    try:
        assert client.post("/model/reload", headers={"X-Admin-Key": "wrong"}).status_code == 401
        assert client.post("/model/reload", headers={"X-Admin-Key": "adm"}).status_code == 200
    finally:
        os.environ.pop("ADMIN_API_KEY")


def test_service_reports_not_ready_when_no_model_exists(tmp_path):
    import os

    os.environ["MODELS_DIR"] = str(tmp_path)
    from src.serving import api

    importlib.reload(api)
    with TestClient(api.app) as c:
        assert c.get("/health").status_code == 200   # process is alive
        assert c.get("/ready").status_code == 503    # but not ready
        assert c.post("/predict", json=PAYLOAD).status_code == 503
