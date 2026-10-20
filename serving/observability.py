"""
Observability for the prediction API: structured logs and Prometheus metrics.

Logs
  One JSON object per line, written to stdout. Every HTTP request produces an
  "http_request" event, and every prediction produces a "prediction" event.
  Patient features are never logged. Only the outcome and the request ID are
  recorded, so requests can be correlated without storing clinical data.

Metrics (exposed at GET /metrics in Prometheus text format)
  api_http_requests_total{method, route, status}       request count
  api_http_request_duration_seconds{method, route}     latency histogram
  api_http_requests_in_flight                          concurrent requests
  api_predictions_total{label}                         predictions by outcome
  api_prediction_probability                           distribution of probabilities
  api_inference_errors_total                           failed model calls
  api_model_loaded                                     1 when the model is loaded

Metric labels use route templates such as "/predict", not raw URLs, so the
number of time series stays bounded.
"""

import json
import logging
import os
import sys
import time
import uuid
from datetime import datetime, timezone
from typing import IO

from fastapi import FastAPI, Request
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

LOGGER_NAME = "heart_disease_api"
# Endpoints that monitoring polls constantly. They are logged at DEBUG only,
# so the access log is not filled with scrape traffic.
QUIET_PATHS = {"/metrics", "/health"}
MAX_REQUEST_ID_LENGTH = 64

# Attributes that every LogRecord has. Anything else was passed via `extra=`.
_STANDARD_ATTRS = set(logging.makeLogRecord({}).__dict__) | {"message", "asctime"}


# ----------------------------------------------------------------------------
# Logging
# ----------------------------------------------------------------------------
class JsonFormatter(logging.Formatter):
    """Render each record as one JSON object, including any `extra=` fields."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc)
            .isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key not in _STANDARD_ATTRS and not key.startswith("_"):
                payload[key] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(stream: IO[str] | None = None) -> logging.Logger:
    """Attach a JSON handler to the service logger. Safe to call more than once."""
    level = os.environ.get("LOG_LEVEL", "INFO").upper()
    logger = logging.getLogger(LOGGER_NAME)
    logger.handlers.clear()

    handler = logging.StreamHandler(stream or sys.stdout)
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
class ServiceMetrics:
    """Metric definitions. Each app gets its own registry, so several apps can
    run in one process (for example, in tests) without name clashes."""

    def __init__(self, registry: CollectorRegistry):
        self.requests_total = Counter(
            "api_http_requests_total", "HTTP requests by method, route and status",
            ["method", "route", "status"], registry=registry)
        self.request_latency = Histogram(
            "api_http_request_duration_seconds", "HTTP request latency in seconds",
            ["method", "route"],
            buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
            registry=registry)
        self.in_flight = Gauge(
            "api_http_requests_in_flight", "Requests currently being processed",
            registry=registry)
        self.predictions_total = Counter(
            "api_predictions_total", "Predictions by outcome label",
            ["label"], registry=registry)
        self.prediction_probability = Histogram(
            "api_prediction_probability", "Predicted probability of heart disease",
            buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
            registry=registry)
        self.inference_errors_total = Counter(
            "api_inference_errors_total", "Model calls that raised an error",
            registry=registry)
        self.model_loaded = Gauge(
            "api_model_loaded", "1 when the model is loaded, otherwise 0",
            registry=registry)


# ----------------------------------------------------------------------------
# Request middleware
# ----------------------------------------------------------------------------
def install_request_logging(app: FastAPI, metrics: ServiceMetrics) -> None:
    """Log and measure every request.

    The request ID comes from the X-Request-ID header when the client sends one,
    otherwise it is generated. It is echoed back in the response and stored on
    request.state, so prediction events can be linked to their request.
    """
    log = logging.getLogger(LOGGER_NAME)

    @app.middleware("http")
    async def log_and_measure(request: Request, call_next):
        incoming = request.headers.get("x-request-id", "")[:MAX_REQUEST_ID_LENGTH]
        request_id = incoming or uuid.uuid4().hex
        request.state.request_id = request_id

        started = time.perf_counter()
        status_code = 500  # overwritten below. Stays 500 if the app raises.
        metrics.in_flight.inc()
        try:
            response = await call_next(request)
            status_code = response.status_code
            response.headers["X-Request-ID"] = request_id
            return response
        finally:
            elapsed = time.perf_counter() - started
            metrics.in_flight.dec()

            # Route template, for example "/predict". Unmatched URLs share one label.
            route = request.scope.get("route")
            route_label = route.path if route is not None else "unmatched"

            metrics.requests_total.labels(request.method, route_label,
                                          str(status_code)).inc()
            metrics.request_latency.labels(request.method, route_label).observe(elapsed)

            level = logging.DEBUG if request.url.path in QUIET_PATHS else logging.INFO
            log.log(level, "request completed", extra={
                "event": "http_request",
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "route": route_label,
                "status": status_code,
                "latency_ms": round(elapsed * 1000, 2),
            })
