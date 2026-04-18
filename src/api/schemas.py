"""
Pydantic v2 request/response schemas for the Fraud Detection API.
"""

from typing import List, Literal, Optional
from pydantic import BaseModel, Field


class TransactionRequest(BaseModel):
    amount: float = Field(..., gt=0, description="Transaction amount in USD")
    merchant_category: str = Field(default="unknown", description="Merchant category code")
    hour: int = Field(default=12, ge=0, le=23, description="Hour of transaction (UTC)")
    is_weekend: int = Field(default=0, ge=0, le=1)
    card_tx_last_1h: int = Field(default=0, ge=0, description="Transactions on this card in last 1h")
    card_tx_last_24h: int = Field(default=0, ge=0)
    amount_deviation: float = Field(default=0.0, description="Z-score deviation from card mean")
    amount_log: float = Field(default=0.0)
    # PCA-anonymized behavioral features (V1–V10 for brevity)
    v1: Optional[float] = 0.0
    v2: Optional[float] = 0.0
    v3: Optional[float] = 0.0
    v4: Optional[float] = 0.0
    v5: Optional[float] = 0.0

    model_config = {"json_schema_extra": {
        "example": {
            "amount": 284.95,
            "merchant_category": "online_retail",
            "hour": 2,
            "is_weekend": 0,
            "card_tx_last_1h": 5,
            "amount_deviation": 3.2,
            "v1": -1.359807,
            "v2": -0.072781,
        }
    }}


class PredictionResponse(BaseModel):
    transaction_id: str
    fraud_probability: float = Field(..., ge=0, le=1)
    prediction: Literal["FRAUD", "LEGITIMATE"]
    confidence: Literal["HIGH", "MEDIUM", "LOW"]
    model_version: str
    latency_ms: float


class BatchPredictionRequest(BaseModel):
    transactions: List[TransactionRequest]


class BatchPredictionResponse(BaseModel):
    predictions: List[dict]
    total: int
    fraud_count: int
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    model_version: str
    model_loaded: bool
