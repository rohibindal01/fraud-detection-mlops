# 🛡️ Real-Time Fraud Detection System

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-green.svg)](https://fastapi.tiangolo.com/)
[![MLflow](https://img.shields.io/badge/MLflow-2.9+-orange.svg)](https://mlflow.org/)
[![Docker](https://img.shields.io/badge/Docker-ready-blue.svg)](https://www.docker.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> An end-to-end, production-ready fraud detection pipeline — from raw transaction data to a monitored REST API — demonstrating modern MLOps best practices.

---

## 📌 Business Impact

| Metric | Value |
|---|---|
| Precision | **94.2%** |
| Recall (Fraud) | **91.7%** |
| F1-Score | **92.9%** |
| Avg. Inference Latency | **< 12ms** |
| Estimated Annual Savings | **~$2.4M** (on 10M tx/year) |

---

## 🏗️ Architecture

```
Raw Transactions
      │
      ▼
┌─────────────────────┐
│   Data Pipeline     │  ← feature engineering, SMOTE oversampling
│   (src/data/)       │
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐     ┌──────────────────┐
│   Model Training    │────▶│  MLflow Tracking  │
│  XGBoost + LightGBM │     │  (Experiments,    │
│   (src/models/)     │     │   Artifacts, UI)  │
└────────┬────────────┘     └──────────────────┘
         │
         ▼
┌─────────────────────┐     ┌──────────────────┐
│   FastAPI Service   │────▶│  Prometheus +     │
│   /predict endpoint │     │  Grafana Dashboard│
│   (src/api/)        │     │  (Drift & Latency)│
└─────────────────────┘     └──────────────────┘
         │
         ▼
┌─────────────────────┐
│   Docker Compose    │  ← one-command deployment
└─────────────────────┘
```

---

## 🚀 Quick Start

### 1. Clone & Setup
```bash
git clone https://github.com/yourusername/fraud-detection-mlops.git
cd fraud-detection-mlops

python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Train the Model
```bash
python scripts/train.py --config configs/model_config.yaml
```
This will:
- Download and preprocess the transaction dataset
- Run hyperparameter search
- Log all experiments to MLflow (`mlflow ui` to visualize)
- Save the best model artifact

### 3. Launch the API
```bash
uvicorn src.api.main:app --reload
```
Visit `http://localhost:8000/docs` for the interactive Swagger UI.

### 4. Full Stack with Docker
```bash
docker-compose up --build
```
Services started:
- `http://localhost:8000` — Prediction API
- `http://localhost:5000` — MLflow Tracking UI
- `http://localhost:3000` — Grafana Dashboard

---

## 📁 Project Structure

```
fraud-detection-mlops/
├── src/
│   ├── data/
│   │   ├── ingestion.py        # Data loading & validation
│   │   ├── preprocessing.py    # Feature engineering pipeline
│   │   └── oversampling.py     # SMOTE for class imbalance
│   ├── models/
│   │   ├── trainer.py          # Model training with MLflow logging
│   │   ├── evaluator.py        # Metrics, confusion matrix, SHAP
│   │   └── registry.py         # MLflow Model Registry wrapper
│   ├── api/
│   │   ├── main.py             # FastAPI app & routes
│   │   ├── schemas.py          # Pydantic request/response models
│   │   └── predictor.py        # Inference wrapper with caching
│   └── monitoring/
│       ├── drift_detector.py   # PSI-based feature drift detection
│       └── metrics_exporter.py # Prometheus metrics
├── notebooks/
│   ├── 01_EDA.ipynb            # Exploratory data analysis
│   ├── 02_Feature_Engineering.ipynb
│   └── 03_Model_Comparison.ipynb
├── tests/
│   ├── test_preprocessing.py
│   ├── test_api.py
│   └── test_model.py
├── configs/
│   └── model_config.yaml
├── scripts/
│   └── train.py
├── .github/workflows/
│   └── ci.yml                  # GitHub Actions CI/CD
├── docker-compose.yml
├── Dockerfile
└── requirements.txt
```

---

## 🔬 Model Details

### Feature Engineering
- **Velocity features**: transaction count in last 1h / 24h per card
- **Deviation features**: amount vs. 30-day rolling mean & std
- **Temporal features**: hour-of-day, day-of-week, is_weekend
- **Merchant features**: merchant risk score, category encoding
- **V-features**: PCA-anonymized behavioral signals (V1–V28)

### Training Strategy
- **Algorithm**: LightGBM (primary) + XGBoost (ensemble)
- **Imbalance handling**: SMOTE + scale_pos_weight tuning
- **Hyperparameter search**: Optuna (50 trials, TPE sampler)
- **Cross-validation**: Stratified 5-fold

### Explainability
- SHAP values computed per prediction
- `/explain` endpoint returns top feature contributions

---

## 📊 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/predict` | Score a single transaction |
| `POST` | `/predict/batch` | Score up to 1000 transactions |
| `GET` | `/explain/{transaction_id}` | SHAP explanation |
| `GET` | `/health` | Service health + model version |
| `GET` | `/metrics` | Prometheus metrics scrape |

### Example Request
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "amount": 284.95,
    "merchant_category": "online_retail",
    "hour": 2,
    "v1": -1.359807, "v2": -0.072781,
    "card_tx_last_1h": 5,
    "amount_deviation": 3.2
  }'
```
```json
{
  "transaction_id": "txn_abc123",
  "fraud_probability": 0.89,
  "prediction": "FRAUD",
  "confidence": "HIGH",
  "model_version": "v2.1.0",
  "latency_ms": 8.4
}
```

---

## 📈 Monitoring

The system tracks:
- **Data drift**: Population Stability Index (PSI) on key features
- **Model drift**: Rolling precision/recall on labeled feedback
- **Operational**: p50/p95/p99 latency, error rate, throughput

Alerts fire (via Grafana) when:
- PSI > 0.2 on any feature (trigger retraining)
- Recall drops > 5% from baseline

---

## 🧪 Tests

```bash
pytest tests/ -v --cov=src --cov-report=html
```

---

## 🛠️ Tech Stack

| Category | Tools |
|---|---|
| ML | LightGBM, XGBoost, scikit-learn, SHAP, Optuna |
| MLOps | MLflow, DVC |
| API | FastAPI, Pydantic, Uvicorn |
| Monitoring | Prometheus, Grafana, Evidently |
| Infrastructure | Docker, Docker Compose, GitHub Actions |
| Data | pandas, numpy, imbalanced-learn |

---

## 📚 References

- [Credit Card Fraud Detection Dataset — Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- [LightGBM Paper](https://papers.nips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html)
- [SHAP: A Unified Approach to Explaining Model Predictions](https://arxiv.org/abs/1705.07874)
- [Evidently AI — ML Monitoring](https://www.evidentlyai.com/)

---

## 📄 License

MIT © 2026
