"""Testable helpers for loading saved bundles and preparing predictions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

from automl.exceptions import DataValidationError, ModelArtifactError
from automl.engine import PipelineResult
from automl.preprocessing import FeatureMetadata
from automl.registry import ModelBundle, ModelRegistry


@dataclass(frozen=True)
class PredictionOutput:
    predictions: list[Any]
    probabilities: pd.DataFrame | None = None


@dataclass(frozen=True)
class FeatureSchemaComparison:
    expected_features: list[str]
    current_features: list[str]
    missing_features: list[str]
    additional_features: list[str]

    @property
    def matches(self) -> bool:
        return not self.missing_features and not self.additional_features


def list_registered_versions(registry: ModelRegistry) -> tuple[list[str], str | None]:
    """Return version IDs and active version from the configured registry."""
    entries = registry.list_versions()
    versions = [str(entry["version"]) for entry in entries]
    if not versions:
        return [], None
    try:
        active = registry.get_active_version()
    except ModelArtifactError:
        active = None
    return versions, active if active in versions else None


def preferred_registered_version(
    registered_versions: list[str], active_version: str | None
) -> str | None:
    """Choose the active version when available, otherwise the first registered one."""
    if not registered_versions:
        return None
    return active_version if active_version in registered_versions else registered_versions[0]


def load_registered_bundle(registry: ModelRegistry, version: str) -> ModelBundle:
    """Load a specific saved model bundle through the registry API."""
    return registry.load(version)


def save_pipeline_result(registry: ModelRegistry, result: PipelineResult) -> ModelBundle:
    """Save a current pipeline result as the registry's next active version."""
    return registry.save(result)


def compare_feature_schema(
    expected_features: Iterable[str],
    dataset_columns: Iterable[str],
    *,
    target_column: str | None = None,
) -> FeatureSchemaComparison:
    """Compare model inputs with uploaded dataset columns, excluding its target."""
    expected = list(dict.fromkeys(str(name) for name in expected_features))
    current = list(
        dict.fromkeys(
            str(name)
            for name in dataset_columns
            if target_column is None or name != target_column
        )
    )
    current_set = set(current)
    expected_set = set(expected)
    return FeatureSchemaComparison(
        expected_features=expected,
        current_features=current,
        missing_features=[name for name in expected if name not in current_set],
        additional_features=[name for name in current if name not in expected_set],
    )


def build_single_feature_frame(
    feature_metadata: FeatureMetadata, values: Mapping[str, Any]
) -> pd.DataFrame:
    """Create one row in the bundle's raw input feature order."""
    columns = feature_metadata.numerical_columns + feature_metadata.categorical_columns
    missing = [column for column in columns if column not in values]
    if missing:
        raise DataValidationError("Prediction inputs are missing values for: " + ", ".join(missing))
    return pd.DataFrame([[values[column] for column in columns]], columns=columns)


def predict_with_bundle(bundle: ModelBundle, features: pd.DataFrame) -> PredictionOutput:
    """Predict through ModelBundle and include probabilities when available."""
    predictions = np.asarray(bundle.predict(features)).tolist()
    probabilities: pd.DataFrame | None = None
    predict_proba = getattr(bundle.model, "predict_proba", None)
    if callable(predict_proba):
        try:
            inference_features = features.drop(
                columns=[bundle.metadata.target_column], errors="ignore"
            )
            transformed = bundle.preprocessor.transform(inference_features)
            scores = np.asarray(predict_proba(transformed))
            classes = getattr(bundle.model, "classes_", None)
            labels = list(classes) if classes is not None else list(range(scores.shape[1]))
            probabilities = pd.DataFrame(scores, columns=[str(label) for label in labels])
        except Exception:
            # Probabilities are supplementary; a compatible predict() result is
            # still useful if this estimator cannot calculate them.
            probabilities = None
    return PredictionOutput(predictions=predictions, probabilities=probabilities)
