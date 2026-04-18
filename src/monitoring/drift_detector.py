"""
Production drift monitoring using Population Stability Index (PSI).
Fires alerts when feature distributions shift significantly.

PSI < 0.1  → No drift
PSI 0.1–0.2 → Moderate drift (monitor closely)
PSI > 0.2  → Significant drift → trigger retraining
"""

import numpy as np
import pandas as pd
from loguru import logger
from typing import Dict, List, Tuple

PSI_ALERT_THRESHOLD = 0.2
PSI_WARN_THRESHOLD = 0.1


def compute_psi(expected: np.ndarray, actual: np.ndarray, n_bins: int = 10) -> float:
    """
    Compute Population Stability Index between reference and current distributions.

    Args:
        expected: Reference distribution (training data)
        actual: Current distribution (live traffic)
        n_bins: Number of equal-width bins

    Returns:
        PSI score (0 = identical, >0.2 = significant drift)
    """
    bins = np.percentile(expected, np.linspace(0, 100, n_bins + 1))
    bins[0] = -np.inf
    bins[-1] = np.inf

    expected_pct = np.histogram(expected, bins=bins)[0] / len(expected)
    actual_pct = np.histogram(actual, bins=bins)[0] / len(actual)

    # Avoid log(0)
    expected_pct = np.where(expected_pct == 0, 1e-6, expected_pct)
    actual_pct = np.where(actual_pct == 0, 1e-6, actual_pct)

    psi = np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))
    return float(psi)


class DriftDetector:
    """
    Monitors feature drift between training reference and live traffic.

    Usage:
        detector = DriftDetector(reference_df)
        alerts = detector.check(live_df)
    """

    def __init__(self, reference_df: pd.DataFrame, features: List[str] = None):
        self.reference_df = reference_df
        self.features = features or [c for c in reference_df.columns
                                      if reference_df[c].dtype in [np.float64, np.int64]]
        self.psi_history: List[Dict] = []

    def check(self, current_df: pd.DataFrame) -> Dict[str, float]:
        """
        Check PSI for all features. Returns dict of {feature: psi_score}.
        Logs alerts for drifting features.
        """
        results = {}
        for feat in self.features:
            if feat not in current_df.columns:
                continue
            ref = self.reference_df[feat].dropna().values
            cur = current_df[feat].dropna().values
            if len(cur) < 50:
                logger.warning(f"Too few samples for drift check on '{feat}': {len(cur)}")
                continue
            psi = compute_psi(ref, cur)
            results[feat] = round(psi, 4)

            if psi > PSI_ALERT_THRESHOLD:
                logger.error(f"🚨 DRIFT ALERT: '{feat}' PSI={psi:.4f} — retraining recommended")
            elif psi > PSI_WARN_THRESHOLD:
                logger.warning(f"⚠️  DRIFT WARN:  '{feat}' PSI={psi:.4f} — monitor closely")

        self.psi_history.append(results)
        return results

    def summary(self) -> pd.DataFrame:
        """Return PSI history as a DataFrame."""
        return pd.DataFrame(self.psi_history)
