"""Persistable model bundle and inference helper."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any

import pandas as pd

from automl.exceptions import DataValidationError
from automl.preprocessing import FeatureMetadata


@dataclass(frozen=True)
class ArtifactMetadata:
    fingerprint: str
    target_column: str
    task_type: str
    metric: str
    validation_metrics: dict[str, dict[str, float]]
    test_metrics: dict[str, float]
    created_at: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ModelBundle:
    """Model and fitted preprocessing needed to make compatible predictions.

    If an input frame includes the target column, it is discarded before the
    required feature-column check and transformation.
    """

    version: str
    model_name: str
    model: Any
    preprocessor: Any
    feature_metadata: FeatureMetadata
    metadata: ArtifactMetadata

    def predict(self, features: pd.DataFrame) -> Any:
        if not isinstance(features, pd.DataFrame):
            raise DataValidationError("Prediction features must be a pandas DataFrame")
        if features.empty:
            raise DataValidationError("Prediction features contain no rows")

        inference_features = features.drop(
            columns=[self.metadata.target_column], errors="ignore"
        )
        required = (
            self.feature_metadata.numerical_columns
            + self.feature_metadata.categorical_columns
        )
        missing = [name for name in required if name not in inference_features.columns]
        if missing:
            raise DataValidationError(
                "Prediction features are missing required columns: " + ", ".join(missing)
            )

        transformed = self.preprocessor.transform(inference_features)
        return self.model.predict(transformed)


def make_artifact_metadata(
    *,
    fingerprint: str,
    target_column: str,
    task_type: str,
    metric: str,
    validation_metrics: dict[str, dict[str, float]],
    test_metrics: dict[str, float],
) -> ArtifactMetadata:
    return ArtifactMetadata(
        fingerprint=fingerprint,
        target_column=target_column,
        task_type=task_type,
        metric=metric,
        validation_metrics=validation_metrics,
        test_metrics=test_metrics,
        created_at=datetime.now().astimezone().isoformat(),
    )
