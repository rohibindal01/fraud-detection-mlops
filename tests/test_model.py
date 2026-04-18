"""Tests for drift detection and PSI computation."""

import numpy as np
import pandas as pd
import pytest

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.monitoring.drift_detector import compute_psi, DriftDetector


def test_psi_identical_distributions():
    """PSI should be ~0 for identical distributions."""
    data = np.random.normal(0, 1, 10000)
    psi = compute_psi(data, data)
    assert psi < 0.01, f"Expected near-zero PSI for identical distributions, got {psi}"


def test_psi_clearly_different_distributions():
    """PSI should be high for completely different distributions."""
    ref = np.random.normal(0, 1, 5000)
    cur = np.random.normal(10, 1, 5000)  # completely different mean
    psi = compute_psi(ref, cur)
    assert psi > 0.2, f"Expected high PSI for drifted distribution, got {psi}"


def test_drift_detector_no_drift():
    np.random.seed(42)
    ref = pd.DataFrame({"amount": np.random.normal(100, 20, 1000),
                         "hour": np.random.randint(0, 24, 1000)})
    cur = pd.DataFrame({"amount": np.random.normal(100, 20, 500),
                         "hour": np.random.randint(0, 24, 500)})

    detector = DriftDetector(ref, features=["amount", "hour"])
    results = detector.check(cur)

    for feat, psi in results.items():
        assert psi < 0.2, f"Unexpected drift for '{feat}': PSI={psi}"


def test_drift_detector_with_drift():
    np.random.seed(42)
    ref = pd.DataFrame({"amount": np.random.normal(100, 10, 1000)})
    cur = pd.DataFrame({"amount": np.random.normal(500, 10, 500)})  # drifted

    detector = DriftDetector(ref, features=["amount"])
    results = detector.check(cur)

    assert results["amount"] > 0.2, "Expected PSI > 0.2 for drifted amount"
