"""
MLflow Model Registry helper: promotes models through Staging → Production.
"""

import mlflow
from mlflow.tracking import MlflowClient
from loguru import logger


class ModelRegistry:
    """Thin wrapper around MLflow Model Registry for lifecycle management."""

    def __init__(self, tracking_uri: str = "http://localhost:5000"):
        mlflow.set_tracking_uri(tracking_uri)
        self.client = MlflowClient()

    def get_latest_version(self, model_name: str, stage: str = "Staging") -> str:
        """Return version number of latest model in given stage."""
        versions = self.client.get_latest_versions(model_name, stages=[stage])
        if not versions:
            raise ValueError(f"No model '{model_name}' in stage '{stage}'")
        return versions[0].version

    def promote_to_production(self, model_name: str, version: str):
        """Promote a model version from Staging to Production."""
        self.client.transition_model_version_stage(
            name=model_name,
            version=version,
            stage="Production",
            archive_existing_versions=True,
        )
        logger.success(f"Promoted {model_name} v{version} → Production")

    def archive(self, model_name: str, version: str):
        """Archive an old model version."""
        self.client.transition_model_version_stage(
            name=model_name,
            version=version,
            stage="Archived",
        )
        logger.info(f"Archived {model_name} v{version}")

    def add_description(self, model_name: str, version: str, description: str):
        self.client.update_model_version(
            name=model_name,
            version=version,
            description=description,
        )

    def list_versions(self, model_name: str):
        versions = self.client.search_model_versions(f"name='{model_name}'")
        for v in versions:
            logger.info(f"  v{v.version} | stage={v.current_stage} | run={v.run_id[:8]}")
        return versions
