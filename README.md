# Data Drift & Model Monitoring with FastAPI, Prometheus, and Grafana

This is a hands-on tutorial that builds a small but complete model-monitoring stack from scratch. By the end you'll have a FastAPI service serving predictions, a background job that watches incoming traffic for statistical drift against the training data, Prometheus scraping and alerting on all of it, and a Grafana dashboard you can watch in real time.

Everything here is a working project, not just snippets — you can `docker compose up` it and see drift appear on screen within a couple of minutes.

## What "data drift" actually means

A model is trained once on a fixed dataset, but the world it operates in keeps changing. Data drift is when the statistical distribution of incoming production data diverges from the distribution the model was trained on — a sensor gets recalibrated, a new customer segment shows up, a currency switches from USD to EUR, an upstream ETL job silently changes units. The model itself doesn't change, but its assumptions about the world quietly become wrong, and accuracy degrades without anyone touching the code.

This is different from concept drift (the relationship between inputs and the correct output changes) and from simple data quality issues (nulls, malformed rows), though in practice teams often lump all three under "drift" and handle them with similar tooling. The detector in this tutorial focuses specifically on input-feature drift: are the features arriving in production statistically different from the features the model saw during training?

## Architecture

Three pieces, wired together with Docker Compose:

```
client (simulate_traffic.py)
        │  HTTP POST /predict
        ▼
┌─────────────────────────┐
│   FastAPI app (api)     │
│  - /predict              │──── feature vectors ───▶ background DriftMonitor
│  - /metrics (Prometheus) │                          (KS-test vs reference data)
│  - /reference            │
└───────────┬──────────────┘
            │ scraped every 5s
            ▼
      ┌───────────┐        ┌───────────┐
      │ Prometheus │──────▶│  Grafana   │
      │ (storage + │       │ (dashboards│
      │  alerting) │       │  + alerts) │
      └───────────┘        └───────────┘
```

The app exposes metrics, Prometheus pulls and stores them on a timer, and Grafana queries Prometheus to render dashboards. This pull-based model is the standard Prometheus pattern — your app doesn't push anything anywhere, it just answers a `/metrics` request whenever Prometheus asks.

## Project layout

```
model-monitoring-tutorial/
├── docker-compose.yml
├── app/
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── train_model.py        # trains the model + saves reference data, run at build time
│   ├── drift_monitor.py       # sliding window + KS-test drift detector
│   └── main.py                 # FastAPI app: /predict, /metrics, /reference
├── client/
│   ├── requirements.txt
│   └── simulate_traffic.py    # sends normal traffic, then drifted traffic
├── prometheus/
│   ├── prometheus.yml
│   └── alert_rules.yml
└── grafana/
    └── provisioning/
        ├── datasources/datasource.yml
        └── dashboards/
            ├── dashboard.yml
            └── model_monitoring.json
```

## Step 1: the model and the reference dataset

`app/train_model.py` trains a `RandomForestClassifier` on a synthetic 6-feature dataset (`sklearn.datasets.make_classification`) and saves two things: the trained model, and a 1,000-row sample of the *training* feature distribution. That sample is the baseline every future request gets compared against — in a real project this would be a sample of your actual training set, pulled from whatever data store you trained from, versioned alongside the model itself.

This runs once, at Docker image build time, so the served image is self-contained.

## Step 2: serving predictions and instrumenting metrics

`app/main.py` is a small FastAPI app with a `/predict` endpoint. Two things matter here. First, wiring up Prometheus is one line:

```python
from prometheus_fastapi_instrumentator import Instrumentator
Instrumentator().instrument(app).expose(app, endpoint="/metrics")
```

That single call gets you `http_requests_total` and `http_request_duration_seconds` broken down by method, path, and status code, for free, with no per-route code. On top of that, the app defines a couple of business-specific metrics by hand using `prometheus_client`:

```python
predictions_total = Counter("model_predictions_total", "...", ["predicted_class"])
prediction_confidence = Histogram("model_prediction_confidence", "...", buckets=(...))
```

Every prediction increments the class counter and records the winning probability into the confidence histogram. This is the general pattern for adding your own metrics to any FastAPI service: define a `Counter`/`Histogram`/`Gauge` at module scope, update it inside your route handler, and it's automatically picked up by the `/metrics` endpoint alongside the auto-instrumented HTTP metrics.

The `/reference` endpoint is a small addition purely for this tutorial's traffic simulator — it returns a sample of the real reference data so the client can generate realistic "no drift" traffic without duplicating the data-generation logic.

## Step 3: detecting drift in the background

This is the core idea, in `app/drift_monitor.py`. Every prediction request appends its feature vector to a fixed-size sliding window (`deque(maxlen=200)`, thread-safe via a lock). Separately, a background thread wakes up every 15 seconds and, for each feature independently, runs a two-sample Kolmogorov–Smirnov test comparing the current window against the reference distribution:

```python
statistic, p_value = ks_2samp(reference_column, current_window_column)
```

The KS test is a good default for this because it's distribution-free — it doesn't assume your features are normally distributed — and it gives you both a distance (the statistic, 0 to 1, higher means more different) and a p-value you can threshold on. A feature is flagged as drifting if `p_value < 0.05`. The fraction of features currently flagged becomes `dataset_drift_share`, and if that share crosses 30% the whole dataset is flagged via `dataset_drift_detected`. Both thresholds (`ALPHA`, `SHARE_THRESHOLD`) are constants at the top of the file — tune them for your own tolerance for false alarms versus missed drift.

Running the comparison on a timer rather than on every request keeps `/predict` latency unaffected by the monitoring logic — the request handler just appends to a list and returns immediately.

This same architecture (sliding window + statistical test against a reference) is exactly what dedicated drift libraries like Evidently or NannyML do under the hood, just with more tests (PSI, Jensen-Shannon, chi-squared for categoricals) and more polished reporting. Once you're comfortable with the approach here, swapping `ks_2samp` for a call into one of those libraries is a natural next step — see "Where to go from here" below.

## Step 4: Prometheus — scraping and alerting

`prometheus/prometheus.yml` tells Prometheus to scrape the app's `/metrics` endpoint every 5 seconds:

```yaml
scrape_configs:
  - job_name: "fastapi-app"
    static_configs:
      - targets: ["api:8000"]
```

`prometheus/alert_rules.yml` defines three alerts: one fires when `dataset_drift_detected` stays at 1 for a full minute, one fires on elevated p95 latency for `/predict`, and one fires on an elevated 5xx rate. These are evaluated by Prometheus itself; wiring them to Slack/email/PagerDuty would mean adding an Alertmanager service, which is intentionally left out here to keep the stack to three containers, but the alert rules are ready to be picked up by one if you add it.

## Step 5: Grafana — visualizing it

The dashboard (`grafana/provisioning/dashboards/model_monitoring.json`) and the Prometheus datasource (`grafana/provisioning/datasources/datasource.yml`) are both auto-provisioned — Grafana reads them on startup, so there's no manual "add datasource, then import dashboard" dance. The dashboard has seven panels: request rate by status code, p95 latency, predictions by class, per-feature KS statistic over time, per-feature p-value over time, a gauge for the overall drift share, and a stat panel that turns red the moment `dataset_drift_detected` flips to 1.

## Running it

You'll need Docker and Docker Compose installed locally — this part runs on your machine, not in this chat.

```bash
cd model-monitoring-tutorial
docker compose up --build
```

Give it 20–30 seconds for all three containers to come up, then:

- API docs: `http://localhost:8000/docs`
- Prometheus: `http://localhost:9090`
- Grafana: `http://localhost:3000` (login `admin` / `admin`, dashboard is under Dashboards → Model Monitoring: Requests, Predictions & Data Drift)

## Step 6: watch drift happen

With the stack running, install the client dependency and run the simulator from your host machine:

```bash
cd client
pip install -r requirements.txt
python simulate_traffic.py --url http://localhost:8000
```

It runs two phases. First it samples real rows from the reference distribution and sends them as-is (with tiny jitter) — drift metrics should stay flat and green. Then it takes those same rows, shifts and rescales half the features, and sends those — within about 15–30 seconds (one or two background check cycles) you should see the KS-statistic panel climb, the p-value panel collapse toward zero, and the drift-share gauge and stat panel turn red. That's the whole loop: synthetic distribution shift in, visible alert-worthy signal out.

To skip straight to the dramatic part: `python simulate_traffic.py --skip-normal --drift-requests 100 --rate 20`.

## Where to go from here

A few natural extensions, roughly in order of effort. Swap the hand-rolled KS test for a dedicated library like Evidently, which adds more test types (PSI for continuous features, chi-squared for categorical ones), HTML drift reports, and target/prediction drift in addition to feature drift. Add Alertmanager as a fourth container and route the existing alert rules to Slack or PagerDuty instead of leaving them sitting unrouted in Prometheus. Track ground-truth labels when they become available (e.g., a delayed feedback loop) and add real accuracy/F1 metrics over time, not just proxy signals like confidence and drift — drift is a leading indicator that something might be wrong, but actual performance metrics are what tell you it is wrong. Finally, persist the reference dataset and model version together (e.g., in MLflow or a model registry) so that when you retrain, the drift baseline updates atomically with the model rather than silently going stale.

## Troubleshooting

If Grafana shows "No data" on the drift panels, give the app a few prediction requests first — the KS test needs at least 30 samples in the sliding window (`MIN_SAMPLES_TO_TEST` in `drift_monitor.py`) before it computes anything. If Prometheus shows the `fastapi-app` target as down, check `docker compose logs api` — most often this means the container is still installing dependencies or training the model on first build. If the Grafana dashboard doesn't appear at all, confirm the `grafana/provisioning` folder is mounted read-only into the container exactly as in `docker-compose.yml`; a common mistake is mounting only the `dashboards` subfolder and missing `datasources`.
