"""Structured prediction logging and in-process metrics: counter, gauge and latency distribution."""
import json
import threading
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

LOG_PATH = Path(__file__).resolve().parents[1] / "logs" / "predictions.jsonl"


class Monitor:
    def __init__(self, log_path=LOG_PATH):
        self.log_path = Path(log_path)
        self.lock = threading.Lock()
        self.total_predictions = 0                      # counter
        self.total_errors = 0                           # counter
        self.recent_flags = deque(maxlen=100)           # backs the gauge
        self.latencies_ms = []                          # latency distribution

    def reset(self, truncate_log=False):
        with self.lock:
            self.total_predictions = self.total_errors = 0
            self.recent_flags.clear(); self.latencies_ms.clear()
            if truncate_log and self.log_path.exists():
                self.log_path.unlink()

    def record_error(self):
        with self.lock:
            self.total_errors += 1

    def record(self, endpoint, model_version, prediction, confidence, latency_ms, flagged=None):
        """Write ONE JSON line: timestamp, model version, endpoint, prediction, confidence, latency. Never the request body."""
        line = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "model_version": model_version, "endpoint": endpoint,
                "prediction": prediction, "confidence": None if confidence is None else round(float(confidence), 4), "latency_ms": round(float(latency_ms), 3)}
        with self.lock:
            self.total_predictions += 1
            self.latencies_ms.append(float(latency_ms))
            if flagged is not None:
                self.recent_flags.append(int(flagged))
            self.log_path.parent.mkdir(exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(line) + "\n")

    def flagged_share(self):                            # gauge: share of the last 100 cancel-risk predictions that were flagged
        return float(np.mean(self.recent_flags)) if self.recent_flags else 0.0

    def latency_percentiles(self):
        a = np.array(self.latencies_ms) if self.latencies_ms else np.array([0.0])
        return {f"P{p}": float(np.percentile(a, p)) for p in (50, 95, 99)}

    def snapshot(self):
        return {"total_predictions": self.total_predictions, "total_errors": self.total_errors,
                "flagged_share_last_100": self.flagged_share(), "latency_ms": self.latency_percentiles()}


monitor = Monitor()
