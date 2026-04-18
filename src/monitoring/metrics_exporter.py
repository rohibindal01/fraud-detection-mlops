"""
Exports custom business metrics to Prometheus for Grafana dashboards.
"""

from prometheus_client import Gauge, Counter, Histogram, Summary

# ── Business metrics ────────────────────────────────────────────────────────
FRAUD_PROBABILITY_DIST = Histogram(
    "fraud_probability_distribution",
    "Distribution of fraud probability scores",
    buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
)

FRAUD_ALERTS_TOTAL = Counter(
    "fraud_alerts_total",
    "Total number of fraud alerts raised",
    ["confidence"],
)

MODEL_DRIFT_PSI = Gauge(
    "model_drift_psi",
    "Population Stability Index per feature",
    ["feature"],
)

BATCH_SIZE = Histogram(
    "prediction_batch_size",
    "Batch sizes for batch prediction requests",
    buckets=[1, 5, 10, 50, 100, 250, 500, 1000],
)

# ── Operational metrics ──────────────────────────────────────────────────────
MODEL_VERSION = Gauge("model_version_info", "Currently loaded model version", ["version"])
RETRAINING_EVENTS = Counter("model_retraining_total", "Number of retraining runs triggered")


def record_prediction(fraud_prob: float, prediction: str, confidence: str):
    """Call this after every prediction to update Prometheus metrics."""
    FRAUD_PROBABILITY_DIST.observe(fraud_prob)
    if prediction == "FRAUD":
        FRAUD_ALERTS_TOTAL.labels(confidence=confidence).inc()


def record_drift(feature: str, psi: float):
    """Update PSI gauge for a feature."""
    MODEL_DRIFT_PSI.labels(feature=feature).set(psi)


def set_model_version(version: str):
    MODEL_VERSION.labels(version=version).set(1)
