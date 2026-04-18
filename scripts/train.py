"""
Training entrypoint. Run from the project root:

    python scripts/train.py --config configs/model_config.yaml
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import yaml
import typer
import pandas as pd
from sklearn.model_selection import train_test_split
from loguru import logger

from src.data.preprocessing import build_feature_pipeline, load_and_validate
from src.data.oversampling import apply_smote
from src.models.trainer import FraudDetectionTrainer

app = typer.Typer()


@app.command()
def train(config: str = "configs/model_config.yaml"):
    with open(config) as f:
        cfg = yaml.safe_load(f)

    logger.info(f"Config loaded from: {config}")

    # ── Load data ─────────────────────────────────────────────────────────
    data_path = cfg["data"]["path"]
    df = load_and_validate(data_path)

    target = cfg["data"]["target_column"]
    X = df.drop(columns=[target])
    y = df[target]

    # ── Split ─────────────────────────────────────────────────────────────
    X_train, X_val, y_train, y_val = train_test_split(
        X, y,
        test_size=cfg["data"]["val_size"],
        stratify=y,
        random_state=42,
    )
    logger.info(f"Train size: {len(X_train):,} | Val size: {len(X_val):,}")

    # ── Feature engineering ───────────────────────────────────────────────
    pipeline = build_feature_pipeline()
    X_train_feat = pipeline.fit_transform(X_train)
    X_val_feat = pipeline.transform(X_val)
    logger.info("Feature engineering complete.")

    # ── SMOTE ─────────────────────────────────────────────────────────────
    if cfg.get("training", {}).get("use_smote", True):
        X_train_feat, y_train = apply_smote(X_train_feat, y_train)

    # ── Train ─────────────────────────────────────────────────────────────
    trainer = FraudDetectionTrainer(
        experiment_name=cfg.get("mlflow", {}).get("experiment_name", "fraud-detection"),
        n_trials=cfg.get("training", {}).get("n_trials", 50),
    )

    trainer.optimize(X_train_feat, y_train)
    model = trainer.train(X_train_feat, y_train, X_val_feat, y_val)

    logger.success("✅ Training complete. Model registered in MLflow.")


if __name__ == "__main__":
    app()
