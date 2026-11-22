"""Optuna search helpers for the model families used by AutoML-X."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import optuna
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression

from automl.config.settings import Settings
from automl.exceptions import (
    AllCandidatesFailedError,
    DataValidationError,
    TrainingError,
)
from automl.evaluation.metrics import (
    ClassificationMetrics,
    RegressionMetrics,
    evaluate_classifier,
    evaluate_regressor,
    select_best_model,
)
from automl.models.trainer import TrainingResult
from automl.preprocessing import PreprocessingResult


@dataclass(frozen=True)
class OptimizationResult:
    """Best fitted estimator and reproducible search summary for one family."""

    model_name: str
    best_params: dict[str, Any]
    best_score: float
    best_model: Any
    n_trials: int
    trial_metadata: list[dict[str, Any]]


def optimize_model(
    model_name: str,
    preprocessed_data: PreprocessingResult,
    settings: Settings,
) -> OptimizationResult:
    """Tune one supported model against the configured validation metric.

    ``preprocessed_data`` is produced by ``preprocess_dataset``: its fitted
    preprocessor sees only the training split, while the validation split is
    used solely for selecting hyperparameters. The held-out test split is not
    read by this function.
    """
    _validate_search_data(preprocessed_data, settings)
    supported = _supported_models(settings.training.task_type)
    if model_name not in supported:
        raise ValueError(
            f"Unsupported model '{model_name}' for {settings.training.task_type}; "
            f"choose from: {', '.join(supported)}"
        )
    if settings.optimization.n_trials < 1:
        raise ValueError("Optimization n_trials must be at least 1")

    metric = settings.training.metric
    direction = "minimize" if metric in {"mae", "rmse"} else "maximize"
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction=direction,
        sampler=optuna.samplers.TPESampler(seed=settings.random_seed),
    )

    def objective(trial: optuna.Trial) -> float:
        params = _suggest_parameters(trial, model_name, settings)
        model = _build_model(model_name, settings, params)
        try:
            model.fit(preprocessed_data.X_train, preprocessed_data.y_train.to_numpy())
        except (TypeError, ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
            raise TrainingError(f"Model '{model_name}' failed during optimization: {exc}") from exc
        metric_values = _evaluate(model, preprocessed_data, settings.training.task_type)
        return metric_values.get(metric)

    study.optimize(
        objective,
        n_trials=settings.optimization.n_trials,
        timeout=settings.optimization.timeout_seconds,
        show_progress_bar=False,
        catch=(TrainingError,),
    )
    completed = [trial for trial in study.trials if trial.state == optuna.trial.TrialState.COMPLETE]
    if not completed:
        raise TrainingError(f"All optimization trials failed for model '{model_name}'")

    best_params = dict(study.best_trial.params)
    best_model = _build_model(model_name, settings, best_params)
    try:
        best_model.fit(preprocessed_data.X_train, preprocessed_data.y_train.to_numpy())
    except (TypeError, ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        raise TrainingError(f"Best model '{model_name}' failed during refit: {exc}") from exc

    return OptimizationResult(
        model_name=model_name,
        best_params=best_params,
        best_score=float(study.best_value),
        best_model=best_model,
        n_trials=len(completed),
        trial_metadata=[
            {
                "number": trial.number,
                "state": trial.state.name.lower(),
                "value": float(trial.value) if trial.value is not None else None,
            }
            for trial in study.trials
        ],
    )


def optimize_models(
    preprocessed_data: PreprocessingResult,
    settings: Settings,
) -> TrainingResult:
    """Optimize every configured task candidate and return a TrainingResult."""
    names = _supported_models(settings.training.task_type)
    metric_results: dict[str, ClassificationMetrics | RegressionMetrics] = {}
    fitted_models: dict[str, Any] = {}
    failed_models: dict[str, str] = {}

    for name in names:
        try:
            result = optimize_model(name, preprocessed_data, settings)
            fitted_models[name] = result.best_model
            metric_results[name] = _evaluate(
                result.best_model,
                preprocessed_data,
                settings.training.task_type,
            )
        except (DataValidationError, TrainingError, ValueError) as exc:
            failed_models[name] = str(exc)

    if not metric_results:
        raise AllCandidatesFailedError(failed_models)

    best_name = select_best_model(metric_results, settings.training.metric)
    best_model = fitted_models[best_name]
    try:
        test_metrics = _evaluate_test(best_model, preprocessed_data, settings.training.task_type)
    except (DataValidationError, TrainingError) as exc:
        raise TrainingError(f"Final test evaluation failed for model '{best_name}': {exc}") from exc

    return TrainingResult(
        trained_models=fitted_models,
        validation_results=metric_results,
        best_model_name=best_name,
        best_model=best_model,
        test_metrics=test_metrics,
        failed_models=failed_models,
    )


def _supported_models(task_type: str) -> tuple[str, ...]:
    if task_type == "classification":
        return "logistic_regression", "random_forest"
    if task_type == "regression":
        return "linear_regression", "random_forest"
    raise ValueError(f"Unsupported task type: {task_type}")


def _suggest_parameters(
    trial: optuna.Trial, model_name: str, settings: Settings
) -> dict[str, Any]:
    if model_name == "logistic_regression":
        return {
            "C": trial.suggest_float("C", 1e-3, 1e3, log=True),
            "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
        }
    if model_name == "linear_regression":
        return {"fit_intercept": trial.suggest_categorical("fit_intercept", [True, False])}
    return {
        "n_estimators": trial.suggest_int("n_estimators", 30, 120),
        "max_depth": trial.suggest_categorical("max_depth", [None, 4, 8, 16]),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 10),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 5),
        "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", None]),
    }


def _build_model(model_name: str, settings: Settings, params: dict[str, Any]) -> Any:
    if model_name == "logistic_regression":
        return LogisticRegression(max_iter=1000, random_state=settings.random_seed, **params)
    if model_name == "linear_regression":
        return LinearRegression(**params)
    model_class = (
        RandomForestClassifier
        if settings.training.task_type == "classification"
        else RandomForestRegressor
    )
    return model_class(random_state=settings.random_seed, n_jobs=-1, **params)


def _evaluate(
    model: Any,
    data: PreprocessingResult,
    task_type: str,
) -> ClassificationMetrics | RegressionMetrics:
    if task_type == "classification":
        return evaluate_classifier(model, data.X_validation, data.y_validation.to_numpy())
    return evaluate_regressor(model, data.X_validation, data.y_validation.to_numpy())


def _evaluate_test(
    model: Any,
    data: PreprocessingResult,
    task_type: str,
) -> ClassificationMetrics | RegressionMetrics:
    if task_type == "classification":
        return evaluate_classifier(model, data.X_test, data.y_test.to_numpy())
    return evaluate_regressor(model, data.X_test, data.y_test.to_numpy())


def _validate_search_data(data: PreprocessingResult, settings: Settings) -> None:
    for name, features, targets in (
        ("training", data.X_train, data.y_train),
        ("validation", data.X_validation, data.y_validation),
    ):
        array = np.asarray(features)
        if array.ndim != 2 or len(array) == 0 or array.shape[1] == 0:
            raise DataValidationError(f"Optimization {name} features must be a non-empty 2D array")
        if not np.isfinite(np.asarray(array, dtype=float)).all():
            raise DataValidationError(f"Optimization {name} features contain non-finite values")
        target = np.asarray(targets)
        if target.ndim != 1 or len(target) != len(array) or pd.isna(target).any():
            raise DataValidationError(f"Optimization {name} targets are empty, missing, or misaligned")
        if settings.training.task_type == "regression":
            try:
                numeric_target = target.astype(float)
            except (TypeError, ValueError) as exc:
                raise DataValidationError(f"Optimization {name} regression targets must be numeric") from exc
            if not np.isfinite(numeric_target).all():
                raise DataValidationError(f"Optimization {name} regression targets contain non-finite values")
        elif pd.Series(target).nunique(dropna=True) < 2:
            raise DataValidationError(f"Optimization {name} classification targets must contain at least two classes")
