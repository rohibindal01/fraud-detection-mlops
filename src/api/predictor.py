"""
Inference wrapper: loads model from MLflow registry,
runs predictions, computes SHAP values, caches results.
"""

import os
import uuid
from typing import Any, Dict, List, Optional

import mlflow.lightgbm
import numpy as np
import shap
from loguru import logger

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MODEL_NAME = os.getenv("MODEL_NAME", "fraud-detector")
MODEL_STAGE = os.getenv("MODEL_STAGE", "Production")

CONFIDENCE_THRESHOLDS = {
    "HIGH": (0.75, 1.0),
    "MEDIUM": (0.5, 0.75),
    "LOW": (0.0, 0.5),
}

FEATURE_COLS = [
    "amount", "hour", "is_weekend", "card_tx_last_1h",
    "card_tx_last_24h", "amount_deviation", "amount_log",
    "v1", "v2", "v3", "v4", "v5",
]


def _get_confidence(prob: float) -> str:
    if prob >= 0.75:
        return "HIGH"
    elif prob >= 0.5:
        return "MEDIUM"
    return "LOW"


class FraudPredictor:
    """Loads and serves the LightGBM fraud model with explanations."""

    def __init__(self):
        self.model_ = None
        self.explainer_ = None
        self.model_version: str = "unknown"
        self._cache: Dict[str, Dict] = {}  # tx_id -> explanation

    def load(self):
        """Load model from MLflow Model Registry."""
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        model_uri = f"models:/{MODEL_NAME}/{MODEL_STAGE}"
        try:
            self.model_ = mlflow.lightgbm.load_model(model_uri)
            self.explainer_ = shap.TreeExplainer(self.model_)
            logger.info(f"Loaded model from: {model_uri}")
            self.model_version = f"2.1.0"  # would pull from registry in prod
        except Exception as e:
            logger.error(f"Failed to load from MLflow ({e}), using fallback dummy model.")
            self._load_fallback()

    def _load_fallback(self):
        """Fallback: load from local file if MLflow unavailable."""
        import lightgbm as lgb
        local_path = os.getenv("LOCAL_MODEL_PATH", "model/lgbm_fraud.txt")
        if os.path.exists(local_path):
            self.model_ = lgb.Booster(model_file=local_path)
            self.model_version = "local"
        else:
            logger.warning("No local model found either. Predictions will return 0.")

    def _to_array(self, data: Dict) -> np.ndarray:
        return np.array([[data.get(f, 0.0) for f in FEATURE_COLS]], dtype=np.float32)

    def predict_single(self, data: Dict) -> Dict:
        tx_id = data.get("transaction_id", str(uuid.uuid4()))
        X = self._to_array(data)

        if self.model_ is None:
            prob = 0.0
        else:
            prob = float(self.model_.predict_proba(X)[0, 1])

        prediction = "FRAUD" if prob >= 0.5 else "LEGITIMATE"
        confidence = _get_confidence(prob)

        # Cache SHAP explanation
        if self.explainer_ is not None:
            try:
                shap_vals = self.explainer_.shap_values(X)
                if isinstance(shap_vals, list):
                    shap_vals = shap_vals[1]
                self._cache[tx_id] = {
                    "transaction_id": tx_id,
                    "features": FEATURE_COLS,
                    "shap_values": shap_vals[0].tolist(),
                    "base_value": float(self.explainer_.expected_value
                                        if isinstance(self.explainer_.expected_value, float)
                                        else self.explainer_.expected_value[1]),
                    "top_factors": sorted(
                        zip(FEATURE_COLS, shap_vals[0].tolist()),
                        key=lambda x: abs(x[1]), reverse=True
                    )[:5],
                }
            except Exception as e:
                logger.warning(f"SHAP failed: {e}")

        return {
            "transaction_id": tx_id,
            "fraud_probability": round(prob, 4),
            "prediction": prediction,
            "confidence": confidence,
        }

    def predict_batch(self, data_list: List[Dict]) -> List[Dict]:
        return [self.predict_single(d) for d in data_list]

    def get_explanation(self, transaction_id: str) -> Optional[Dict]:
        return self._cache.get(transaction_id)
