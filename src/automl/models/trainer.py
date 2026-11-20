"""Model training and selection for the AutoML pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin, RegressorMixin
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression

from automl.config.settings import Settings
from automl.evaluation.metrics import (
    ClassificationMetrics,
    RegressionMetrics,
    evaluate_classifier,
    evaluate_regressor,
    select_best_model,
)
from automl.exceptions import DataValidationError, TrainingError
from automl.logging_config import get_logger
from automl.preprocessing import PreprocessingResult

logger = get_logger(__name__)

ModelType = ClassifierMixin | RegressorMixin
MetricResult = ClassificationMetrics | RegressionMetrics


@dataclass(frozen=True)
class ModelTrainingResult:
    """Result produced by training a single model."""

    model_name: str
    model: ModelType
    validation_metrics: MetricResult


@dataclass(frozen=True)
class TrainingResult:
    """Complete result of the model training stage."""

    trained_models: dict[str, ModelType]
    validation_results: dict[str, MetricResult]
    best_model_name: str
    best_model: ModelType
    test_metrics: MetricResult
    failed_models: dict[str, str]


def build_classification_models(
    random_seed: int,
) -> dict[str, ClassifierMixin]:
    """
    Build fresh candidate classification models.

    The returned models are intentionally untrained.
    """
    return {
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            random_state=random_seed,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            random_state=random_seed,
            n_jobs=-1,
        ),
    }


def build_regression_models(
    random_seed: int,
) -> dict[str, RegressorMixin]:
    """Build fresh candidate regression models, intentionally untrained."""
    return {
        "linear_regression": LinearRegression(),
        "random_forest": RandomForestRegressor(
            n_estimators=200,
            random_state=random_seed,
            n_jobs=-1,
        ),
    }


def train_single_model(
    model_name: str,
    model: ModelType,
    X_train: np.ndarray,
    y_train: Any,
) -> ModelType:
    """Fit one candidate model using only training data."""
    if len(X_train) != len(y_train):
        raise DataValidationError(
            f"Training features and targets have different lengths "
            f"for model '{model_name}'"
        )

    if len(y_train) == 0:
        raise DataValidationError(
            f"Cannot train model '{model_name}' on an empty dataset"
        )

    logger.info(
        "Training model '%s' on %d rows and %d features",
        model_name,
        X_train.shape[0],
        X_train.shape[1],
    )

    try:
        model.fit(X_train, y_train)
    except (TypeError, ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        raise TrainingError(
            f"Model '{model_name}' failed during training: {exc}"
        ) from exc

    logger.info(
        "Model '%s' training completed",
        model_name,
    )

    return model


def train_models(
    preprocessed_data: PreprocessingResult,
    settings: Settings,
) -> TrainingResult:
    """
    Train candidate models, select the best using validation data,
    and evaluate the selected model once on the held-out test data.

    Model selection never uses the test set.
    """
    _validate_training_data(preprocessed_data, settings.training.task_type)

    if settings.training.task_type == "classification":
        candidate_models = build_classification_models(
            random_seed=settings.random_seed,
        )
        evaluate_model = evaluate_classifier
    else:
        candidate_models = build_regression_models(
            random_seed=settings.random_seed,
        )
        evaluate_model = evaluate_regressor

    successful_models: dict[str, ModelTrainingResult] = {}
    failed_models: dict[str, str] = {}

    for model_name, model in candidate_models.items():
        try:
            trained_model = train_single_model(
                model_name=model_name,
                model=model,
                X_train=preprocessed_data.X_train,
                y_train=preprocessed_data.y_train.to_numpy(),
            )
        except TrainingError as exc:
            failed_models[model_name] = str(exc)
            logger.exception("Model '%s' failed during training", model_name)
            continue

        try:
            validation_metrics = evaluate_model(
                trained_model,
                preprocessed_data.X_validation,
                preprocessed_data.y_validation.to_numpy(),
            )
        except (TrainingError, DataValidationError) as exc:
            failed_models[model_name] = str(exc)
            logger.exception(
                "Model '%s' failed during validation: %s",
                model_name,
                exc,
            )
            continue

        successful_models[model_name] = ModelTrainingResult(
            model_name=model_name,
            model=trained_model,
            validation_metrics=validation_metrics,
        )
        logger.info(
            "Model '%s' validation %s=%.4f",
            model_name,
            settings.training.metric,
            validation_metrics.get(settings.training.metric),
        )

    validation_results = {
        name: result.validation_metrics
        for name, result in successful_models.items()
    }

    if not validation_results:
        details = "; ".join(
            f"{name}: {error}"
            for name, error in failed_models.items()
        )

        raise TrainingError(
            "All candidate models failed during training/evaluation"
            + (f": {details}" if details else "")
        )

    best_model_name = select_best_model(
        validation_results=validation_results,
        metric=settings.training.metric,
    )

    best_model = successful_models[best_model_name].model

    logger.info(
        "Selected model '%s'. Running final test evaluation.",
        best_model_name,
    )

    try:
        test_metrics = evaluate_model(
            best_model,
            preprocessed_data.X_test,
            preprocessed_data.y_test.to_numpy(),
        )
    except (TrainingError, DataValidationError) as exc:
        raise TrainingError(
            f"Final test evaluation failed for model "
            f"'{best_model_name}': {exc}"
        ) from exc

    return TrainingResult(
        trained_models={
            name: result.model for name, result in successful_models.items()
        },
        validation_results=validation_results,
        best_model_name=best_model_name,
        best_model=best_model,
        test_metrics=test_metrics,
        failed_models=failed_models,
    )


def _validate_training_data(
    preprocessed_data: PreprocessingResult,
    task_type: str,
) -> None:
    """Validate that all required model-training splits are usable."""
    if preprocessed_data.X_train.shape[0] == 0:
        raise DataValidationError("Training dataset is empty")

    if preprocessed_data.X_validation.shape[0] == 0:
        raise DataValidationError("Validation dataset is empty")

    if preprocessed_data.X_test.shape[0] == 0:
        raise DataValidationError("Test dataset is empty")

    if len(preprocessed_data.y_train) != preprocessed_data.X_train.shape[0]:
        raise DataValidationError(
            "Training features and targets have different lengths"
        )

    if (
        len(preprocessed_data.y_validation)
        != preprocessed_data.X_validation.shape[0]
    ):
        raise DataValidationError(
            "Validation features and targets have different lengths"
        )

    if len(preprocessed_data.y_test) != preprocessed_data.X_test.shape[0]:
        raise DataValidationError(
            "Test features and targets have different lengths"
        )

    if preprocessed_data.X_train.shape[1] == 0:
        raise DataValidationError(
            "Training dataset contains zero transformed features"
        )

    feature_splits = {
        "Training": preprocessed_data.X_train,
        "Validation": preprocessed_data.X_validation,
        "Test": preprocessed_data.X_test,
    }
    for split_name, features in feature_splits.items():
        try:
            finite_features = np.isfinite(np.asarray(features, dtype=float)).all()
        except (TypeError, ValueError) as exc:
            raise DataValidationError(
                f"{split_name} features must contain numeric values: {exc}"
            ) from exc
        if not finite_features:
            raise DataValidationError(
                f"{split_name} features contain non-finite values"
            )

    target_splits = {
        "Training": preprocessed_data.y_train,
        "Validation": preprocessed_data.y_validation,
        "Test": preprocessed_data.y_test,
    }
    for split_name, targets in target_splits.items():
        target_values = np.asarray(targets)
        if pd.isna(target_values).any():
            raise DataValidationError(
                f"{split_name} targets contain missing values"
            )
        if task_type == "regression":
            if not pd.api.types.is_numeric_dtype(target_values.dtype):
                raise DataValidationError(
                    f"{split_name} regression targets must be numeric"
                )
            if not np.isfinite(target_values).all():
                raise DataValidationError(
                    f"{split_name} regression targets contain non-finite values"
                )
        elif np.issubdtype(target_values.dtype, np.number):
            if not np.isfinite(target_values).all():
                raise DataValidationError(
                    f"{split_name} targets contain non-finite values"
                )
        elif any(
            isinstance(value, (int, float, np.number)) and not np.isfinite(value)
            for value in target_values.flat
        ):
            raise DataValidationError(
                f"{split_name} targets contain non-finite values"
            )
