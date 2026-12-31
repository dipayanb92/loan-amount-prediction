"""Checks for api.py. Run with: python test_api.py"""
from fastapi.testclient import TestClient

from api import app

GOOD_APPLICANT = {
    "age": 36,
    "annual_income": 472500.0,
    "employment_years": 0.6,
    "credit_utilisation": 0.291,
    "debt_to_income": 0.128,
    "enquiries_6m": 2,
    "past_due_30_count": 0,
    "home_status": "Own",
}


def test_health():
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"


def test_predict_single():
    with TestClient(app) as client:
        resp = client.post("/predict", json=GOOD_APPLICANT)
        assert resp.status_code == 200
        assert resp.json()["predicted_loan_amount"] > 0


def test_predict_missing_income_is_allowed():
    applicant = {**GOOD_APPLICANT, "annual_income": None}
    with TestClient(app) as client:
        resp = client.post("/predict", json=applicant)
        assert resp.status_code == 200


def test_predict_rejects_bad_age():
    applicant = {**GOOD_APPLICANT, "age": 5}
    with TestClient(app) as client:
        resp = client.post("/predict", json=applicant)
        assert resp.status_code == 422


def test_predict_batch():
    with TestClient(app) as client:
        resp = client.post("/predict/batch", json={"applicants": [GOOD_APPLICANT, GOOD_APPLICANT]})
        assert resp.status_code == 200
        preds = resp.json()["predictions"]
        assert len(preds) == 2


if __name__ == "__main__":
    test_health()
    test_predict_single()
    test_predict_missing_income_is_allowed()
    test_predict_rejects_bad_age()
    test_predict_batch()
    print("All checks passed.")
