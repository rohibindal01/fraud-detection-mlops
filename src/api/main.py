"""
FastAPI prediction service for real-time fraud scoring.
Endpoints: /predict, /predict/batch, /explain, /health, /metrics
"""

import time
import uuid
from contextlib import asynccontextmanager
from typing import List, Optional

import mlflow.lightgbm
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from starlette.responses import Response

from .schemas import (
    TransactionRequest,
    PredictionResponse,
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthResponse,
)
from .predictor import FraudPredictor


# ── Prometheus metrics ──────────────────────────────────────────────────────
REQUEST_COUNT = Counter("fraud_api_requests_total", "Total prediction requests",
                         ["endpoint", "result"])
LATENCY = Histogram("fraud_api_latency_seconds", "Prediction latency",
                     buckets=[0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0])
FRAUD_RATE = Counter("fraud_predictions_total", "Predictions by class", ["prediction"])


# ── App lifecycle ───────────────────────────────────────────────────────────
predictor: Optional[FraudPredictor] = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global predictor
    logger.info("Loading fraud detection model from MLflow registry...")
    predictor = FraudPredictor()
    predictor.load()
    logger.info(f"Model loaded: version {predictor.model_version}")
    yield
    logger.info("Shutting down fraud detection service.")


app = FastAPI(
    title="Fraud Detection API",
    description="Real-time transaction fraud scoring with SHAP explainability.",
    version="2.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Endpoints ────────────────────────────────────────────────────────────────

@app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
async def predict(request: TransactionRequest):
    """Score a single transaction for fraud probability."""
    start = time.perf_counter()
    try:
        result = predictor.predict_single(request.model_dump())
    except Exception as e:
        REQUEST_COUNT.labels(endpoint="predict", result="error").inc()
        raise HTTPException(status_code=500, detail=str(e))

    latency_ms = (time.perf_counter() - start) * 1000
    LATENCY.observe(latency_ms / 1000)
    REQUEST_COUNT.labels(endpoint="predict", result=result["prediction"]).inc()
    FRAUD_RATE.labels(prediction=result["prediction"]).inc()

    return PredictionResponse(
        transaction_id=result.get("transaction_id", str(uuid.uuid4())),
        fraud_probability=result["fraud_probability"],
        prediction=result["prediction"],
        confidence=result["confidence"],
        model_version=predictor.model_version,
        latency_ms=round(latency_ms, 2),
    )


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Inference"])
async def predict_batch(request: BatchPredictionRequest):
    """Score a batch of up to 1,000 transactions."""
    if len(request.transactions) > 1000:
        raise HTTPException(status_code=400, detail="Max batch size is 1,000 transactions.")

    start = time.perf_counter()
    results = predictor.predict_batch([t.model_dump() for t in request.transactions])
    latency_ms = (time.perf_counter() - start) * 1000

    return BatchPredictionResponse(
        predictions=results,
        total=len(results),
        fraud_count=sum(1 for r in results if r["prediction"] == "FRAUD"),
        latency_ms=round(latency_ms, 2),
    )


@app.get("/explain/{transaction_id}", tags=["Explainability"])
async def explain(transaction_id: str):
    """Return SHAP feature contributions for a cached transaction."""
    explanation = predictor.get_explanation(transaction_id)
    if explanation is None:
        raise HTTPException(status_code=404, detail="Transaction not found in cache.")
    return explanation


@app.get("/health", response_model=HealthResponse, tags=["Operations"])
async def health():
    """Service liveness and model version check."""
    return HealthResponse(
        status="healthy",
        model_version=predictor.model_version if predictor else "not_loaded",
        model_loaded=predictor is not None and predictor.model_ is not None,
    )


@app.get("/metrics", tags=["Operations"])
async def metrics():
    """Prometheus metrics scrape endpoint."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
