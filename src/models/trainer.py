"""
Model training with MLflow experiment tracking + Optuna hyperparameter optimization.
Trains LightGBM as the primary model and optionally an XGBoost ensemble.
"""

import numpy as np
import mlflow
import mlflow.lightgbm
import mlflow.xgboost
import lightgbm as lgb
import xgboost as xgb
import optuna
import shap
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from loguru import logger
from typing import Any, Dict, Tuple
import os


optuna.logging.set_verbosity(optuna.logging.WARNING)


class FraudDetectionTrainer:
    """
    End-to-end trainer that:
      1. Runs Optuna hyperparameter search (50 trials)
      2. Trains final LightGBM model with best params
      3. Logs everything to MLflow
      4. Computes SHAP values for explainability
    """

    def __init__(self, experiment_name: str = "fraud-detection", n_trials: int = 50):
        self.experiment_name = experiment_name
        self.n_trials = n_trials
        self.best_params_: Dict[str, Any] = {}
        self.model_ = None
        self.shap_explainer_ = None

        mlflow.set_experiment(experiment_name)
        logger.info(f"MLflow experiment: '{experiment_name}'")

    def _objective(self, trial, X_train, y_train) -> float:
        """Optuna objective: maximize average precision via 5-fold CV."""
        params = {
            "objective": "binary",
            "metric": "average_precision",
            "verbosity": -1,
            "boosting_type": "gbdt",
            "num_leaves": trial.suggest_int("num_leaves", 20, 150),
            "max_depth": trial.suggest_int("max_depth", 3, 12),
            "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 100, 1000),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
            "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, 100.0),
        }

        model = lgb.LGBMClassifier(**params, random_state=42, n_jobs=-1)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        scores = cross_val_score(model, X_train, y_train, cv=cv,
                                  scoring="average_precision", n_jobs=-1)
        return scores.mean()

    def optimize(self, X_train, y_train):
        """Run Optuna hyperparameter search."""
        logger.info(f"Starting Optuna search ({self.n_trials} trials)...")
        study = optuna.create_study(direction="maximize",
                                     sampler=optuna.samplers.TPESampler(seed=42))
        study.optimize(
            lambda trial: self._objective(trial, X_train, y_train),
            n_trials=self.n_trials,
            show_progress_bar=True,
        )
        self.best_params_ = study.best_params
        logger.info(f"Best AP: {study.best_value:.4f} | Params: {self.best_params_}")
        return study

    def train(self, X_train, y_train, X_val, y_val) -> lgb.LGBMClassifier:
        """Train final model with best params and log to MLflow."""
        with mlflow.start_run(run_name="lgbm-final") as run:
            logger.info(f"MLflow run: {run.info.run_id}")

            # Train
            model = lgb.LGBMClassifier(
                **self.best_params_,
                random_state=42,
                n_jobs=-1,
            )
            model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                callbacks=[lgb.early_stopping(50), lgb.log_evaluation(100)],
            )

            # Evaluate
            y_prob = model.predict_proba(X_val)[:, 1]
            y_pred = (y_prob >= 0.5).astype(int)

            metrics = {
                "val_roc_auc": roc_auc_score(y_val, y_prob),
                "val_avg_precision": average_precision_score(y_val, y_prob),
                "val_f1": f1_score(y_val, y_pred),
                "val_precision": precision_score(y_val, y_pred),
                "val_recall": recall_score(y_val, y_pred),
            }

            logger.info(f"Validation metrics: {metrics}")

            # Log to MLflow
            mlflow.log_params(self.best_params_)
            mlflow.log_metrics(metrics)
            mlflow.lightgbm.log_model(model, artifact_path="model",
                                       registered_model_name="fraud-detector")

            # SHAP explainability
            self.shap_explainer_ = shap.TreeExplainer(model)
            shap_values = self.shap_explainer_.shap_values(X_val[:200])
            shap.summary_plot(shap_values, X_val[:200], show=False)

            import matplotlib.pyplot as plt
            plt.savefig("/tmp/shap_summary.png", bbox_inches="tight", dpi=150)
            mlflow.log_artifact("/tmp/shap_summary.png")
            plt.close()

            self.model_ = model

        return model

    def get_feature_importance(self, feature_names=None) -> Dict[str, float]:
        """Return sorted feature importances dict."""
        if self.model_ is None:
            raise RuntimeError("Model not trained yet.")
        imp = self.model_.feature_importances_
        names = feature_names or [f"f{i}" for i in range(len(imp))]
        return dict(sorted(zip(names, imp), key=lambda x: x[1], reverse=True))
