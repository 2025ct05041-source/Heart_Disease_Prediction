"""Tests for request logging and Prometheus metrics (serving/observability.py)."""

import io
import json

import joblib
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
def logs():
    return io.StringIO()


@pytest.fixture
def client(model_file, logs):
    with TestClient(create_app(model_file, log_stream=logs)) as test_client:
        yield test_client


def log_events(stream: io.StringIO) -> list[dict]:
    """Parse every JSON log line. A line that is not JSON fails the test."""
    return [json.loads(line) for line in stream.getvalue().splitlines() if line.strip()]


def events_of_type(stream: io.StringIO, event: str) -> list[dict]:
    return [e for e in log_events(stream) if e.get("event") == event]


# ----------------------------------------------------------------------------
# Request IDs
# ----------------------------------------------------------------------------
def test_client_request_id_is_echoed(client):
    response = client.post("/predict", json=SAMPLE, headers={"X-Request-ID": "abc-123"})

    assert response.headers["X-Request-ID"] == "abc-123"


def test_request_id_is_generated_when_absent(client):
    response = client.get("/docs")

    assert len(response.headers["X-Request-ID"]) == 32


# ----------------------------------------------------------------------------
# Structured logs
# ----------------------------------------------------------------------------
def test_each_request_is_logged_as_json(client, logs):
    client.post("/predict", json=SAMPLE, headers={"X-Request-ID": "req-1"})

    event = events_of_type(logs, "http_request")[-1]
    assert event["request_id"] == "req-1"
    assert event["method"] == "POST"
    assert event["route"] == "/predict"
    assert event["status"] == 200
    assert event["latency_ms"] >= 0
    assert event["level"] == "INFO"
    assert "timestamp" in event


def test_validation_errors_are_logged_with_422(client, logs):
    client.post("/predict", json={**SAMPLE, "cp": 9})

    assert events_of_type(logs, "http_request")[-1]["status"] == 422


def test_prediction_event_is_logged_without_patient_features(client, logs):
    response = client.post("/predict", json=SAMPLE, headers={"X-Request-ID": "req-2"})

    predictions = events_of_type(logs, "prediction")
    assert len(predictions) == 1
    event = predictions[0]
    assert event["request_id"] == "req-2"
    assert event["prediction"] == response.json()["prediction"]
    # Privacy: no clinical feature may appear in the log record
    assert not set(FEATURES) & set(event)


def test_logs_are_one_json_object_per_line(client, logs):
    client.post("/predict", json=SAMPLE)
    client.get("/health")  # quiet path, logged at DEBUG and so not emitted at INFO

    for line in logs.getvalue().splitlines():
        json.loads(line)  # raises if a line is not valid JSON


def test_health_polling_is_not_logged_at_info(client, logs):
    client.get("/health")

    assert all(e.get("path") != "/health" for e in events_of_type(logs, "http_request"))


# ----------------------------------------------------------------------------
# Prometheus metrics
# ----------------------------------------------------------------------------
def test_metrics_endpoint_counts_requests_by_route_and_status(client):
    client.post("/predict", json=SAMPLE)
    client.post("/predict", json={**SAMPLE, "cp": 9})

    text = client.get("/metrics").text

    assert 'api_http_requests_total{method="POST",route="/predict",status="200"} 1.0' in text
    assert 'api_http_requests_total{method="POST",route="/predict",status="422"} 1.0' in text


def test_metrics_include_latency_histogram_and_model_gauge(client):
    client.post("/predict", json=SAMPLE)

    text = client.get("/metrics").text

    assert "api_http_request_duration_seconds_bucket" in text
    assert "api_model_loaded 1.0" in text


def test_prediction_counter_totals_match_requests(client):
    for _ in range(3):
        client.post("/predict", json=SAMPLE)

    text = client.get("/metrics").text
    total = sum(float(line.rsplit(" ", 1)[1]) for line in text.splitlines()
                if line.startswith("api_predictions_total{"))

    assert total == 3.0


def test_each_app_has_its_own_metrics(model_file):
    first = TestClient(create_app(model_file, log_stream=io.StringIO()))
    second = TestClient(create_app(model_file, log_stream=io.StringIO()))

    with first, second:
        first.post("/predict", json=SAMPLE)
        text = second.get("/metrics").text

    assert "api_predictions_total{" not in text
