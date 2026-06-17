"""
DriftMonitor keeps a sliding window of the most recent feature vectors
seen in production and periodically compares that window against a
reference (training-time) distribution using the two-sample
Kolmogorov-Smirnov test.

Why KS test? It's distribution-free (no normality assumption), works on
a single feature at a time, and gives both a distance statistic and a
p-value, which makes it easy to reason about and to turn into alerting
rules. This is the same idea used by drift libraries like Evidently or
NannyML, just implemented directly so you can see exactly what's
happening under the hood.

Metrics published:
  feature_drift_ks_statistic{feature="..."}  gauge, 0..1, higher = more drift
  feature_drift_p_value{feature="..."}       gauge, 0..1, lower  = more drift
  feature_drift_detected{feature="..."}      gauge, 1 if p_value < ALPHA else 0
  dataset_drift_share                        gauge, fraction of features currently drifting
  dataset_drift_detected                     gauge, 1 if dataset_drift_share >= SHARE_THRESHOLD
"""
import threading
import time
from collections import deque

import numpy as np
from scipy.stats import ks_2samp
from prometheus_client import Gauge

ALPHA = 0.05            # p-value threshold for a single feature to be "drifting"
SHARE_THRESHOLD = 0.3   # fraction of drifting features needed to call the whole dataset drifted
WINDOW_SIZE = 200        # how many recent requests to keep in the sliding window
MIN_SAMPLES_TO_TEST = 30  # don't run the test until we have at least this many points
CHECK_INTERVAL_SECONDS = 15

feature_drift_ks = Gauge(
    "feature_drift_ks_statistic", "KS statistic vs reference distribution", ["feature"]
)
feature_drift_p = Gauge(
    "feature_drift_p_value", "KS test p-value vs reference distribution", ["feature"]
)
feature_drift_flag = Gauge(
    "feature_drift_detected", "1 if this feature is currently drifting", ["feature"]
)
dataset_drift_share = Gauge(
    "dataset_drift_share", "Fraction of features currently flagged as drifting"
)
dataset_drift_flag = Gauge(
    "dataset_drift_detected", "1 if the dataset as a whole is considered drifted"
)


class DriftMonitor:
    def __init__(self, reference_data: np.ndarray, feature_names: list[str]):
        self.reference_data = reference_data
        self.feature_names = feature_names
        self.window = deque(maxlen=WINDOW_SIZE)
        self.lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()

    def record(self, feature_vector: list[float]):
        with self.lock:
            self.window.append(feature_vector)

    def _run_loop(self):
        while not self._stop.is_set():
            self._check_drift()
            self._stop.wait(CHECK_INTERVAL_SECONDS)

    def _check_drift(self):
        with self.lock:
            if len(self.window) < MIN_SAMPLES_TO_TEST:
                return
            current = np.array(self.window)

        drifting_count = 0
        for i, name in enumerate(self.feature_names):
            ref_col = self.reference_data[:, i]
            cur_col = current[:, i]
            statistic, p_value = ks_2samp(ref_col, cur_col)

            is_drifting = p_value < ALPHA
            if is_drifting:
                drifting_count += 1

            feature_drift_ks.labels(feature=name).set(statistic)
            feature_drift_p.labels(feature=name).set(p_value)
            feature_drift_flag.labels(feature=name).set(1 if is_drifting else 0)

        share = drifting_count / len(self.feature_names)
        dataset_drift_share.set(share)
        dataset_drift_flag.set(1 if share >= SHARE_THRESHOLD else 0)
