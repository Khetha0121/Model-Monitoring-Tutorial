"""
FastAPI service that:
  1. Serves predictions from a pre-trained sklearn model
  2. Exposes standard HTTP metrics (request count, latency, status codes)
     via prometheus-fastapi-instrumentator
  3. Exposes custom business metrics: predictions by class, prediction
     confidence, and per-feature data-drift metrics via DriftMonitor
"""
from contextlib import asynccontextmanager

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from prometheus_client import Counter, Histogram
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel, conlist

from drift_monitor import DriftMonitor

MODEL_PATH = "model.joblib"
REFERENCE_PATH = "reference.npz"

model = None
drift_monitor: DriftMonitor | None = None
N_FEATURES = None

predictions_total = Counter(
    "model_predictions_total", "Total predictions made, by predicted class", ["predicted_class"]
)
prediction_confidence = Histogram(
    "model_prediction_confidence",
    "Predicted class probability (confidence) for the winning class",
    buckets=(0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0),
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, drift_monitor, N_FEATURES

    model = joblib.load(MODEL_PATH)

    ref = np.load(REFERENCE_PATH, allow_pickle=True)
    reference_data = ref["data"]
    feature_names = list(ref["feature_names"])
    N_FEATURES = reference_data.shape[1]

    drift_monitor = DriftMonitor(reference_data, feature_names)
    drift_monitor.start()

    yield

    drift_monitor.stop()


app = FastAPI(title="Model Monitoring Demo", lifespan=lifespan)

# This single line wires up /metrics and instruments every request
# automatically: request count, latency histogram, and in-progress
# requests, broken down by method/path/status code.
Instrumentator().instrument(app).expose(app, endpoint="/metrics")


class PredictRequest(BaseModel):
    features: conlist(float, min_length=1)


class PredictResponse(BaseModel):
    predicted_class: int
    confidence: float


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/reference")
def reference_sample(n: int = 50):
    """Returns a small random sample of the reference (training-time)
    distribution. Used by client/simulate_traffic.py to generate
    realistic 'no drift' baseline traffic without having to duplicate
    the data-generation logic from train_model.py."""
    ref = drift_monitor.reference_data
    idx = np.random.choice(len(ref), size=min(n, len(ref)), replace=False)
    return {"features": ref[idx].tolist()}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if len(req.features) != N_FEATURES:
        raise HTTPException(
            status_code=422,
            detail=f"Expected {N_FEATURES} features, got {len(req.features)}",
        )

    x = np.array(req.features).reshape(1, -1)
    proba = model.predict_proba(x)[0]
    predicted_class = int(np.argmax(proba))
    confidence = float(proba[predicted_class])

    predictions_total.labels(predicted_class=str(predicted_class)).inc()
    prediction_confidence.observe(confidence)

    # Feed this request's feature vector into the drift monitor's
    # sliding window. The actual KS-test comparison happens on a
    # background timer, not on every request, to keep /predict fast.
    drift_monitor.record(req.features)

    return PredictResponse(predicted_class=predicted_class, confidence=confidence)
