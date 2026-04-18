"""
FastAPI endpoint tests using TestClient.
"""

import pytest
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


# Mock the predictor so we don't need a real model
mock_predictor = MagicMock()
mock_predictor.model_version = "test-v1"
mock_predictor.model_ = MagicMock()
mock_predictor.predict_single.return_value = {
    "transaction_id": "txn_test_001",
    "fraud_probability": 0.92,
    "prediction": "FRAUD",
    "confidence": "HIGH",
}
mock_predictor.predict_batch.return_value = [
    {"transaction_id": f"txn_{i}", "fraud_probability": 0.1,
     "prediction": "LEGITIMATE", "confidence": "LOW"}
    for i in range(3)
]


@pytest.fixture
def client():
    with patch("src.api.main.predictor", mock_predictor):
        from src.api.main import app
        with TestClient(app) as c:
            yield c


def test_health_endpoint(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "healthy"
    assert "model_version" in data


def test_predict_fraud(client):
    payload = {
        "amount": 5000.0,
        "merchant_category": "online_retail",
        "hour": 3,
        "card_tx_last_1h": 10,
        "amount_deviation": 5.0,
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["prediction"] in ("FRAUD", "LEGITIMATE")
    assert 0 <= data["fraud_probability"] <= 1
    assert "transaction_id" in data
    assert "latency_ms" in data


def test_predict_batch(client):
    payload = {
        "transactions": [
            {"amount": 50.0, "hour": 14} for _ in range(3)
        ]
    }
    resp = client.post("/predict/batch", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["total"] == 3


def test_batch_size_limit(client):
    payload = {
        "transactions": [{"amount": 1.0} for _ in range(1001)]
    }
    resp = client.post("/predict/batch", json=payload)
    assert resp.status_code == 422 or resp.status_code == 400


def test_metrics_endpoint(client):
    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert b"fraud_api" in resp.content or b"python" in resp.content
