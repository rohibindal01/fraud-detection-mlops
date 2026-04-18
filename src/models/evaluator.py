"""
Model evaluation utilities: metrics, plots, and SHAP summaries.
All plots are saved as artifacts for MLflow logging.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    RocCurveDisplay,
    PrecisionRecallDisplay,
)
from loguru import logger
from typing import Dict, Optional
import shap


class ModelEvaluator:
    """Computes and visualises model evaluation results."""

    def __init__(self, output_dir: str = "/tmp/eval_plots"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def evaluate(self, model, X_val, y_val, threshold: float = 0.5) -> Dict[str, float]:
        """Compute full suite of classification metrics."""
        y_prob = model.predict_proba(X_val)[:, 1]
        y_pred = (y_prob >= threshold).astype(int)

        metrics = {
            "roc_auc": roc_auc_score(y_val, y_prob),
            "avg_precision": average_precision_score(y_val, y_prob),
            "precision": float(np.sum((y_pred == 1) & (y_val == 1)) / (np.sum(y_pred == 1) + 1e-9)),
            "recall": float(np.sum((y_pred == 1) & (y_val == 1)) / (np.sum(y_val == 1) + 1e-9)),
        }
        metrics["f1"] = 2 * metrics["precision"] * metrics["recall"] / (
            metrics["precision"] + metrics["recall"] + 1e-9)

        logger.info("Evaluation Metrics:")
        for k, v in metrics.items():
            logger.info(f"  {k:20s}: {v:.4f}")

        logger.info("\n" + classification_report(y_val, y_pred,
                                                  target_names=["Legitimate", "Fraud"]))
        return metrics

    def plot_confusion_matrix(self, y_true, y_pred, save: bool = True) -> str:
        cm = confusion_matrix(y_true, y_pred)
        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(cm, cmap="Blues")
        plt.colorbar(im, ax=ax)
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["Legitimate", "Fraud"])
        ax.set_yticklabels(["Legitimate", "Fraud"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        ax.set_title("Confusion Matrix")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=14)
        plt.tight_layout()
        path = os.path.join(self.output_dir, "confusion_matrix.png")
        if save:
            plt.savefig(path, dpi=150)
        plt.close()
        return path

    def plot_roc_and_pr(self, model, X_val, y_val, save: bool = True):
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        RocCurveDisplay.from_estimator(model, X_val, y_val, ax=axes[0])
        axes[0].set_title("ROC Curve")
        axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4)

        PrecisionRecallDisplay.from_estimator(model, X_val, y_val, ax=axes[1])
        axes[1].set_title("Precision-Recall Curve")

        plt.tight_layout()
        path = os.path.join(self.output_dir, "roc_pr_curves.png")
        if save:
            plt.savefig(path, dpi=150)
        plt.close()
        return path

    def plot_feature_importance(self, model, feature_names, top_n: int = 20, save: bool = True):
        importances = model.feature_importances_
        idx = np.argsort(importances)[-top_n:]

        fig, ax = plt.subplots(figsize=(8, 6))
        ax.barh(np.array(feature_names)[idx], importances[idx], color="#4C72B0")
        ax.set_xlabel("Feature Importance (Gain)")
        ax.set_title(f"Top {top_n} Features")
        plt.tight_layout()
        path = os.path.join(self.output_dir, "feature_importance.png")
        if save:
            plt.savefig(path, dpi=150)
        plt.close()
        return path

    def all_plots(self, model, X_val, y_val, feature_names=None, threshold=0.5):
        """Generate and return paths to all evaluation plots."""
        y_prob = model.predict_proba(X_val)[:, 1]
        y_pred = (y_prob >= threshold).astype(int)
        paths = [
            self.plot_confusion_matrix(y_val, y_pred),
            self.plot_roc_and_pr(model, X_val, y_val),
        ]
        if feature_names:
            paths.append(self.plot_feature_importance(model, feature_names))
        return paths
