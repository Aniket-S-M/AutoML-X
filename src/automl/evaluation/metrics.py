"""Evaluation utilities for classification models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin, RegressorMixin
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    r2_score,
)

from automl.exceptions import DataValidationError, TrainingError
from automl.logging_config import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class ClassificationMetrics:
    """Classification metrics calculated for a model."""

    accuracy: float
    precision: float
    recall: float
    f1: float

    def as_dict(self) -> dict[str, float]:
        """Return metrics as a serializable dictionary."""
        return {
            "accuracy": self.accuracy,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
        }

    def get(self, metric_name: str) -> float:
        """Return a metric by name."""
        normalized_name = metric_name.strip().lower()

        metrics = self.as_dict()

        if normalized_name not in metrics:
            supported = ", ".join(metrics.keys())
            raise DataValidationError(
                f"Unsupported evaluation metric '{metric_name}'. "
                f"Supported metrics: {supported}"
            )

        return metrics[normalized_name]


@dataclass(frozen=True)
class RegressionMetrics:
    """Regression metrics calculated for a model."""

    mae: float
    rmse: float
    r2: float

    def as_dict(self) -> dict[str, float]:
        """Return metrics as a serializable dictionary."""
        return {"mae": self.mae, "rmse": self.rmse, "r2": self.r2}

    def get(self, metric_name: str) -> float:
        """Return a metric by name."""
        normalized_name = metric_name.strip().lower()
        metrics = self.as_dict()
        if normalized_name not in metrics:
            supported = ", ".join(metrics.keys())
            raise DataValidationError(
                f"Unsupported evaluation metric '{metric_name}'. "
                f"Supported metrics: {supported}"
            )
        return metrics[normalized_name]


def evaluate_classifier(
    model: ClassifierMixin,
    X: np.ndarray,
    y: np.ndarray,
) -> ClassificationMetrics:
    """
    Evaluate a fitted classification model.

    Precision, recall and F1 use weighted averaging so that this
    function supports both binary and multiclass classification.
    """
    _validate_evaluation_data(X, y)
    _validate_classification_labels(y, "Classification targets")

    try:
        predictions = model.predict(X)
    except (TypeError, ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        raise TrainingError(f"Classification model prediction failed: {exc}") from exc
    _validate_classification_labels(predictions, "Classification predictions")
    if np.asarray(predictions).ndim != 1 or len(predictions) != len(y):
        raise DataValidationError(
            "Classification predictions must be a one-dimensional array matching the targets"
        )

    try:
        metrics = ClassificationMetrics(
            accuracy=float(accuracy_score(y, predictions)),
            precision=float(
                precision_score(
                    y,
                    predictions,
                    average="weighted",
                    zero_division=0,
                )
            ),
            recall=float(
                recall_score(
                    y,
                    predictions,
                    average="weighted",
                    zero_division=0,
                )
            ),
            f1=float(
                f1_score(
                    y,
                    predictions,
                    average="weighted",
                    zero_division=0,
                )
            ),
        )
    except (TypeError, ValueError) as exc:
        raise DataValidationError(f"Invalid classification evaluation input: {exc}") from exc
    _validate_metric_values(metrics.as_dict(), "Classification")

    logger.info(
        "Evaluation completed: accuracy=%.4f precision=%.4f "
        "recall=%.4f f1=%.4f",
        metrics.accuracy,
        metrics.precision,
        metrics.recall,
        metrics.f1,
    )

    return metrics


def evaluate_regressor(
    model: RegressorMixin,
    X: np.ndarray,
    y: np.ndarray,
) -> RegressionMetrics:
    """Evaluate a fitted regression model."""
    _validate_evaluation_data(X, y)
    _validate_numeric_finite_values(y, "Regression targets")
    if len(y) < 2:
        raise DataValidationError("R2 evaluation requires at least two target values")

    try:
        predictions = model.predict(X)
    except (TypeError, ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        raise TrainingError(f"Regression model prediction failed: {exc}") from exc

    _validate_numeric_finite_values(predictions, "Regression predictions")
    if np.asarray(predictions).ndim != 1 or len(predictions) != len(y):
        raise DataValidationError(
            "Regression predictions must be a one-dimensional array matching the targets"
        )

    try:
        metrics = RegressionMetrics(
            mae=float(mean_absolute_error(y, predictions)),
            rmse=float(np.sqrt(mean_squared_error(y, predictions))),
            r2=float(r2_score(y, predictions)),
        )
    except (TypeError, ValueError) as exc:
        raise DataValidationError(f"Invalid regression evaluation input: {exc}") from exc
    _validate_metric_values(metrics.as_dict(), "Regression")

    logger.info(
        "Evaluation completed: mae=%.4f rmse=%.4f r2=%.4f",
        metrics.mae,
        metrics.rmse,
        metrics.r2,
    )
    return metrics


def select_best_model(
    validation_results: Mapping[str, ClassificationMetrics | RegressionMetrics],
    metric: str,
) -> str:
    """
    Select the best model using validation metrics.

    The test set must never be involved in model selection.
    """
    if not validation_results:
        raise DataValidationError(
            "Cannot select a model because no validation results are available"
        )

    normalized_metric = metric.strip().lower()

    supported_metrics = {
        "accuracy",
        "precision",
        "recall",
        "f1",
        "mae",
        "rmse",
        "r2",
    }

    if normalized_metric not in supported_metrics:
        supported = ", ".join(sorted(supported_metrics))
        raise DataValidationError(
            f"Unsupported model-selection metric '{metric}'. "
            f"Supported metrics: {supported}"
        )

    for model_name, result in validation_results.items():
        _validate_metric_values(result.as_dict(), f"Validation metrics for model '{model_name}'")

    metric_getter = lambda model_name: validation_results[model_name].get(
        normalized_metric
    )
    # Python's min/max preserve mapping order on ties, so the first candidate wins.
    if normalized_metric in {"mae", "rmse"}:
        best_model_name = min(validation_results, key=metric_getter)
    else:
        best_model_name = max(validation_results, key=metric_getter)

    logger.info(
        "Selected best model '%s' using validation metric '%s' "
        "with score %.4f",
        best_model_name,
        normalized_metric,
        validation_results[best_model_name].get(normalized_metric),
    )

    return best_model_name


def _validate_evaluation_data(X: np.ndarray, y: np.ndarray) -> None:
    if len(X) != len(y):
        raise DataValidationError(
            "Feature and target lengths must match during evaluation"
        )
    if len(y) == 0:
        raise DataValidationError("Cannot evaluate a model on an empty dataset")
    _validate_numeric_finite_values(X, "Evaluation features")


def _validate_classification_labels(values: np.ndarray, label: str) -> None:
    array = np.asarray(values)
    if pd.isna(array).any():
        raise DataValidationError(f"{label} contain missing values")
    if np.issubdtype(array.dtype, np.number) and not np.isfinite(array).all():
        raise DataValidationError(f"{label} contain non-finite values")
    if array.dtype == object and any(
        isinstance(value, (int, float, np.number)) and not np.isfinite(value)
        for value in array.flat
    ):
        raise DataValidationError(f"{label} contain non-finite values")


def _validate_numeric_finite_values(values: np.ndarray, label: str) -> None:
    array = np.asarray(values)
    if not np.issubdtype(array.dtype, np.number):
        raise DataValidationError(f"{label} must be numeric")
    if not np.isfinite(array).all():
        raise DataValidationError(f"{label} contain non-finite values")


def _validate_metric_values(metrics: Mapping[str, float], label: str) -> None:
    for metric_name, value in metrics.items():
        try:
            finite = bool(np.isfinite(value))
        except (TypeError, ValueError):
            finite = False
        if not finite:
            raise DataValidationError(
                f"{label} contain a non-finite or invalid '{metric_name}' score"
            )
