# Monitoring Guide: API Logs, Metrics, and Dashboards

This guide covers the request logging and monitoring stack for the prediction API.
It runs locally with Docker Compose: the API, Prometheus, Grafana, and a traffic generator.

## 1. What is built

| Layer | What it records | Where to see it |
|---|---|---|
| Request log | One JSON line per request: request ID, method, route, status, latency | `docker compose logs api` |
| Prediction log | One JSON line per prediction: outcome, probability, model version | `docker compose logs api` |
| Metrics | Request counts and latency, predictions by outcome, probability distribution, in-flight requests, model status | `http://localhost:8000/metrics`, Prometheus, Grafana |
| Dashboard | Panels for traffic, errors, latency percentiles, outcomes and model status | `http://localhost:3000` |

Patient features are **never** logged. A prediction event records only the outcome, the probability, and the request ID. This keeps clinical data out of the logs while still allowing requests to be traced.

## 2. Run the stack

From the project root, after `train_final_model.py` has run:

```powershell
docker compose -f docker-compose.monitoring.yml up --build
```

Wait until the `loadgen` container has finished (it sends 400 requests over about 80 seconds), then open:

- **Grafana:** http://localhost:3000, log in as `admin` / `admin`, then open the dashboard **Heart Disease API** in the folder **Heart Disease**
- **Prometheus:** http://localhost:9090/targets should show `heart-disease-api` as **UP**
- **Metrics:** http://localhost:8000/metrics
- **API docs:** http://localhost:8000/docs

To stop: `docker compose -f docker-compose.monitoring.yml down`.

Grafana's password is a demo credential set in the Compose file. Change it before sharing the stack.

## 3. Read the logs

```powershell
docker compose -f docker-compose.monitoring.yml logs -f api
```

Each line is a standalone JSON object. A prediction request produces two lines, an `http_request` event and a `prediction` event, which share a `request_id`:

```json
{"timestamp": "...", "level": "INFO", "logger": "heart_disease_api", "message": "request completed", "event": "http_request", "request_id": "3f2a...", "method": "POST", "path": "/predict", "route": "/predict", "status": 200, "latency_ms": 4.82}
{"timestamp": "...", "level": "INFO", "logger": "heart_disease_api", "message": "prediction", "event": "prediction", "request_id": "3f2a...", "prediction": 0, "label": "No disease", "probability_disease": 0.1234, "confidence": 0.8766, "model_version": "data-sha256:..."}
```

These lines show the format, not real output. Your own log lines will have your values.

To filter the logs, pipe them through a JSON tool, for example:

```powershell
docker compose -f docker-compose.monitoring.yml logs api | Select-String '"event": "http_request"'
```

To trace one request, search for its `request_id`. Send your own ID with the `X-Request-ID` header to make this easy:

```powershell
curl.exe -X POST http://localhost:8000/predict -H "Content-Type: application/json" -H "X-Request-ID: demo-001" -d "@sample_request.json"
```

## 4. Metrics

| Metric | Type | Meaning |
|---|---|---|
| `api_http_requests_total{method,route,status}` | counter | Requests by route and status code |
| `api_http_request_duration_seconds{method,route}` | histogram | Latency, for percentiles |
| `api_http_requests_in_flight` | gauge | Requests being processed now |
| `api_predictions_total{label}` | counter | Predictions by outcome |
| `api_prediction_probability` | histogram | Distribution of predicted probabilities |
| `api_inference_errors_total` | counter | Model calls that failed (should stay at 0) |
| `api_model_loaded` | gauge | 1 when the model is loaded |

Routes are labelled by template (`/predict`), not by raw URL. This keeps the number of time series small.

Useful PromQL queries, which you can paste into Prometheus at http://localhost:9090:

```promql
sum by (route) (rate(api_http_requests_total[1m]))                                  # request rate
sum(rate(api_http_requests_total{status=~"5.."}[5m])) / sum(rate(api_http_requests_total[5m]))  # 5xx ratio
histogram_quantile(0.95, sum by (le) (rate(api_http_request_duration_seconds_bucket[5m])))      # p95 latency
sum by (label) (increase(api_predictions_total[1h]))                                # outcomes in the last hour
```

## 5. Dashboard panels

The **Heart Disease API** dashboard has three rows:

- **Status row:** model loaded, requests in flight, predictions in the last hour, 5xx error rate, inference errors, p95 latency
- **Traffic row:** request rate by route, responses by status code (the 422 line should be visible because of the invalid requests in the traffic generator)
- **Quality row:** latency percentiles, predictions by outcome, the median and 90th percentile of predicted probability, requests in flight

A healthy service shows the model as loaded, a 5xx error rate near zero, inference errors at zero, and a steady request rate.

## 6. Test the alerts you would set

These checks confirm the monitoring reacts to failures:

1. **Errors:** send a request the model cannot process, or stop the model file, and watch the 5xx panel.
2. **Stopped service:** run `docker compose -f docker-compose.monitoring.yml stop api`. The Prometheus target goes **DOWN** within about 5 seconds, and the "Model loaded" panel stops updating.
3. **Load:** run `python scripts\generate_traffic.py --requests 1000 --delay 0 --url http://localhost:8000` to see the rate and in-flight panels rise.

## 7. Screenshots for the report

1. The Compose services running (`docker compose ps`)
2. Prometheus Targets page showing `heart-disease-api` as UP
3. The `/metrics` page, showing the `api_http_requests_total` lines
4. A log excerpt showing an `http_request` and a `prediction` line that share a `request_id`
5. The full Grafana dashboard, with data in every panel, taken with the time range set to the last hour
6. A close-up of the status row
7. The Prometheus query for the 5xx ratio, with a graph

Capture each one with Windows Snipping Tool (Win+Shift+S).

## 8. Design decisions

- **Structured logs** (JSON, one object per line) can be searched and aggregated by tools such as Loki, Elasticsearch, or CloudWatch without parsing free text.
- **Request IDs** link the logs to each other, and the client can supply its own, which makes end-to-end tracing possible.
- **Metrics and logs are separate.** Metrics answer "how many, how fast, how often", and logs answer "what happened in this request".
- **Per-app registries** let the API be created many times in one process, which the tests rely on.
- **Quiet health checks.** `/health` and `/metrics` are logged at DEBUG only, so scrape traffic does not flood the logs.
- **Privacy.** Clinical features are not logged, and the metrics contain no patient data.

## 9. Limitations and next steps

- Logs are written to stdout only. For retention and search in production, ship them to a log store such as Loki, Elasticsearch, or CloudWatch Logs.
- There are no alerting rules yet. Prometheus alert rules (for example, 5xx ratio above 5% for 5 minutes) would be the next step, with Alertmanager sending notifications.
- On Kubernetes, the same metrics can be scraped with the kube-prometheus-stack Helm chart, using a ServiceMonitor that selects the `heart-disease-api` Service.
- Prediction drift (whether the input or output distribution changes over time) is not tracked. The probability histogram is a first step toward it.

## 10. What was not verified here

This guide, the Compose file, the dashboard JSON, and the tests were written without running them, so none has been tested in this environment. The first run may need small fixes. The most likely issues are a Grafana panel that needs its query adjusted, or a Prometheus target that shows DOWN because the API container is still starting. Check http://localhost:9090/targets, and the logs with `docker compose logs api`.
