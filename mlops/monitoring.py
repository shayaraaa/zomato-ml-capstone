"""Prediction logging and live metrics for the API.

Each prediction becomes one JSON line in logs/predictions.jsonl with only: timestamp, model version, endpoint,
prediction, confidence and latency. Raw requests, personal data and keys are never written.
"""
import json
import os
import threading
from collections import deque
from datetime import datetime, timezone

import numpy as np

LOG_PATH = os.environ.get("PREDICTION_LOG", "logs/predictions.jsonl")
LOG_FIELDS = ["timestamp", "model_version", "endpoint", "prediction", "confidence", "latency_ms"]


class Monitor:
    """In-memory counters: totals, errors, share flagged in the last 100 cancellation calls, latency."""

    def __init__(self, log_path=LOG_PATH, window=100):
        self.log_path = log_path
        self.total = 0
        self.errors = 0
        self.by_endpoint = {}
        self.latencies_ms = []
        self.recent_flags = deque(maxlen=window)
        self._lock = threading.Lock()

    def log_prediction(self, endpoint, model_version, prediction, confidence, latency_ms, flag=None):
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "model_version": model_version,
            "endpoint": endpoint,
            "prediction": prediction,
            "confidence": None if confidence is None else round(float(confidence), 6),
            "latency_ms": round(float(latency_ms), 3),
        }
        assert list(record) == LOG_FIELDS
        with self._lock:
            self.total += 1
            self.by_endpoint[endpoint] = self.by_endpoint.get(endpoint, 0) + 1
            self.latencies_ms.append(float(latency_ms))
            if flag is not None:
                self.recent_flags.append(int(flag))
            os.makedirs(os.path.dirname(self.log_path) or ".", exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
        return record

    def record_error(self):
        with self._lock:
            self.errors += 1

    def latency_percentiles(self):
        if not self.latencies_ms:
            return {"p50_ms": None, "p95_ms": None, "p99_ms": None, "mean_ms": None}
        a = np.asarray(self.latencies_ms)
        return {"p50_ms": float(np.percentile(a, 50)), "p95_ms": float(np.percentile(a, 95)),
                "p99_ms": float(np.percentile(a, 99)), "mean_ms": float(a.mean())}

    def summary(self):
        flagged = (float(np.mean(self.recent_flags)) if self.recent_flags else None)
        return {"total_predictions": self.total, "errors": self.errors, "by_endpoint": dict(self.by_endpoint),
                "flagged_share_last_100_cancel": flagged, "cancel_predictions_in_window": len(self.recent_flags),
                "latency": self.latency_percentiles()}
