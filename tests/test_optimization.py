"""Tests for Optuna-based candidate model optimization."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from automl.config.settings import Settings
from automl.engine import run_automl
from automl.exceptions import DataValidationError
from automl.optimization import optimize_model
from automl.preprocessing import preprocess_dataset


def _classification_frame() -> pd.DataFrame:
    rng = np.random.default_rng(23)
    labels = np.array(["low"] * 60 + ["high"] * 60)
    signal = np.r_[rng.normal(-2, 0.7, 60), rng.normal(2, 0.7, 60)]
    return pd.DataFrame({"signal": signal, "noise": rng.normal(size=120), "target": labels})


def _regression_frame() -> pd.DataFrame:
    feature = np.linspace(-3, 3, 100)
    return pd.DataFrame({"feature": feature, "target": 2 * feature + 0.2})


def _settings(task_type: str = "classification", metric: str | None = None, **optimization):
    selected_metric = metric or ("accuracy" if task_type == "classification" else "mae")
    return Settings(
        data={"target_column": "target", "test_size": 0.2, "validation_size": 0.2},
        training={"task_type": task_type, "metric": selected_metric, "random_seed": 19},
        optimization={"n_trials": 2, **optimization},
    )


def test_classification_optimizer_is_reproducible_and_returns_trial_summary():
    settings = _settings()
    prepared = preprocess_dataset(_classification_frame(), settings)

    first = optimize_model("logistic_regression", prepared, settings)
    second = optimize_model("logistic_regression", prepared, settings)

    assert first.model_name == "logistic_regression"
    assert first.n_trials == 2
    assert first.best_params == second.best_params
    assert first.best_score == pytest.approx(second.best_score)
    assert len(first.trial_metadata) == 2
    assert np.isfinite(first.best_score)
    assert hasattr(first.best_model, "predict")


def test_regression_optimizer_uses_minimization_metric():
    settings = _settings("regression", "mae")
    prepared = preprocess_dataset(_regression_frame(), settings)

    result = optimize_model("random_forest", prepared, settings)

    assert result.n_trials == 2
    assert result.best_score >= 0
    assert result.best_params["n_estimators"] >= 30


def test_optimizer_rejects_unsupported_model_and_invalid_features():
    settings = _settings()
    prepared = preprocess_dataset(_classification_frame(), settings)

    with pytest.raises(ValueError, match="Unsupported model"):
        optimize_model("linear_regression", prepared, settings)

    invalid = replace(prepared, X_train=np.empty((0, prepared.X_train.shape[1])))
    with pytest.raises(DataValidationError, match="training features"):
        optimize_model("logistic_regression", invalid, settings)


def test_enabled_optimization_is_used_by_pipeline():
    settings = _settings(enabled=True, n_trials=1)

    result = run_automl(settings, data_frame=_classification_frame())

    assert result.training.best_model_name in {"logistic_regression", "random_forest"}
    assert set(result.training.validation_results) == set(result.training.trained_models)
    assert set(result.training.test_metrics.as_dict()) == {"accuracy", "precision", "recall", "f1"}
