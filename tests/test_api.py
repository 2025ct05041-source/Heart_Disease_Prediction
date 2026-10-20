"""Tests for the FastAPI prediction service (serving/app.py)."""

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression

from heart_pipeline import FEATURES, build_pipeline
from serving.app import create_app

SAMPLE = {
    "age": 63, "sex": 1, "cp": 1, "trestbps": 145, "chol": 233,
    "fbs": 1, "restecg": 2, "thalach": 150, "exang": 0,
    "oldpeak": 2.3, "slope": 3, "ca": 0, "thal": 6,
}


@pytest.fixture
def model_file(raw_xy, tmp_path):
    X, y = raw_xy
    path = tmp_path / "heart_disease_pipeline.joblib"
    joblib.dump(build_pipeline(LogisticRegression(max_iter=1000)).fit(X, y), path)
    return path


@pytest.fixture
def client(model_file):
    with TestClient(create_app(model_file)) as test_client:
        yield test_client


def test_health_reports_model_loaded(client):
    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_predict_returns_prediction_and_confidence(client):
    response = client.post("/predict", json=SAMPLE)

    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] in (0, 1)
    assert 0.5 <= body["confidence"] <= 1.0
    assert body["label"] == ("Disease" if body["prediction"] == 1 else "No disease")
    assert 0.0 <= body["probability_disease"] <= 1.0
    assert body["threshold"] == 0.5


def test_api_matches_pipeline_probability(client, model_file):
    model = joblib.load(model_file)
    expected = model.predict_proba(pd.DataFrame([SAMPLE])[FEATURES].astype(float))[0, 1]

    body = client.post("/predict", json=SAMPLE).json()

    assert body["probability_disease"] == pytest.approx(round(expected, 4), abs=1e-4)


def test_confidence_is_probability_of_predicted_class(client):
    body = client.post("/predict", json=SAMPLE).json()
    p = body["probability_disease"]
    expected = p if body["prediction"] == 1 else 1 - p

    assert body["confidence"] == pytest.approx(round(expected, 4), abs=1e-4)


def test_optional_fields_may_be_null(client):
    response = client.post("/predict", json={**SAMPLE, "ca": None, "thal": None})

    assert response.status_code == 200


def test_missing_required_field_is_rejected(client):
    payload = {k: v for k, v in SAMPLE.items() if k != "chol"}

    assert client.post("/predict", json=payload).status_code == 422


def test_invalid_category_is_rejected(client):
    assert client.post("/predict", json={**SAMPLE, "cp": 9}).status_code == 422


def test_out_of_range_value_is_rejected(client):
    assert client.post("/predict", json={**SAMPLE, "age": 200}).status_code == 422


def test_unknown_field_is_rejected(client):
    assert client.post("/predict", json={**SAMPLE, "chol_typo": 1}).status_code == 422


def test_service_fails_fast_when_model_is_missing(tmp_path):
    with pytest.raises(RuntimeError, match="Model file not found"):
        with TestClient(create_app(tmp_path / "missing.joblib")):
            pass
