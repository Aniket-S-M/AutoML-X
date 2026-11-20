"""Tests for model training and evaluation."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from automl.config.settings import Settings
from automl.evaluation import metrics as metrics_module
from automl.evaluation.metrics import (
    ClassificationMetrics,
    RegressionMetrics,
    evaluate_classifier,
    evaluate_regressor,
    select_best_model,
)
from automl.exceptions import DataValidationError, TrainingError
from automl.models import trainer as trainer_module
from automl.models.trainer import (
    build_classification_models,
    build_regression_models,
    train_models,
)
from automl.preprocessing import preprocess_dataset


@pytest.fixture
def classification_settings() -> Settings:
    """Return deterministic settings for classification tests."""
    return Settings(
        data={
            "target_column": "target",
            "test_size": 0.2,
            "validation_size": 0.2,
        },
        training={
            "random_seed": 42,
            "metric": "accuracy",
        },
    )


@pytest.fixture
def classification_dataframe() -> pd.DataFrame:
    """Create a deterministic binary classification dataset."""
    rng = np.random.default_rng(42)

    rows_per_class = 60

    class_zero = pd.DataFrame(
        {
            "feature_a": rng.normal(0.0, 0.5, rows_per_class),
            "feature_b": rng.normal(0.0, 0.5, rows_per_class),
            "category": ["A"] * rows_per_class,
            "target": [0] * rows_per_class,
        }
    )
    class_one = pd.DataFrame(
        {
            "feature_a": rng.normal(3.0, 0.5, rows_per_class),
            "feature_b": rng.normal(3.0, 0.5, rows_per_class),
            "category": ["B"] * rows_per_class,
            "target": [1] * rows_per_class,
        }
    )
    return pd.concat([class_zero, class_one], ignore_index=True)


@pytest.fixture
def regression_settings() -> Settings:
    return Settings(
        project={"random_seed": 42},
        data={"target_column": "target", "test_size": 0.2, "validation_size": 0.2},
        training={"task_type": "regression", "metric": "mae"},
    )


@pytest.fixture
def regression_dataframe() -> pd.DataFrame:
    rng = np.random.default_rng(31)
    feature = rng.normal(size=100)
    return pd.DataFrame(
        {
            "feature": feature,
            "category": np.where(feature > 0, "positive", "negative"),
            "target": 3.5 * feature + rng.normal(scale=0.1, size=len(feature)),
        }
    )


@pytest.fixture
def preprocessed_regression_data(regression_dataframe, regression_settings):
    return preprocess_dataset(regression_dataframe, regression_settings)


@pytest.fixture
def preprocessed_classification_data(
    classification_dataframe: pd.DataFrame,
    classification_settings: Settings,
):
    """Return preprocessed classification data."""
    return preprocess_dataset(
        classification_dataframe,
        classification_settings,
    )


def test_build_classification_models_returns_expected_candidates():
    models = build_classification_models(random_seed=42)

    assert set(models) == {
        "logistic_regression",
        "random_forest",
    }


def test_models_receive_configured_random_seed():
    models = build_classification_models(random_seed=123)

    assert models["logistic_regression"].random_state == 123
    assert models["random_forest"].random_state == 123


def test_models_are_returned_unfitted():
    models = build_classification_models(random_seed=42)

    for model in models.values():
        assert not hasattr(model, "classes_")


def test_build_regression_models_returns_unfitted_candidates():
    models = build_regression_models(random_seed=42)

    assert set(models) == {"linear_regression", "random_forest"}
    assert not hasattr(models["linear_regression"], "coef_")
    assert not hasattr(models["random_forest"], "estimators_")


def test_regression_models_receive_random_seed_where_supported():
    models = build_regression_models(random_seed=123)

    assert models["random_forest"].random_state == 123
    assert not hasattr(models["linear_regression"], "random_state")


def test_evaluate_classifier_returns_all_metrics(
    preprocessed_classification_data,
):
    models = build_classification_models(random_seed=42)

    model = models["logistic_regression"]

    model.fit(
        preprocessed_classification_data.X_train,
        preprocessed_classification_data.y_train,
    )

    metrics = evaluate_classifier(
        model,
        preprocessed_classification_data.X_validation,
        preprocessed_classification_data.y_validation,
    )

    assert isinstance(metrics, ClassificationMetrics)

    assert 0.0 <= metrics.accuracy <= 1.0
    assert 0.0 <= metrics.precision <= 1.0
    assert 0.0 <= metrics.recall <= 1.0
    assert 0.0 <= metrics.f1 <= 1.0


@pytest.mark.parametrize("invalid_metric", [np.nan, np.inf])
def test_evaluate_classifier_rejects_non_finite_calculated_metrics(
    invalid_metric, monkeypatch
):
    class FixedPredictionModel:
        def predict(self, X):
            return np.array([0, 1])

    monkeypatch.setattr(metrics_module, "accuracy_score", lambda y, predictions: invalid_metric)

    with pytest.raises(DataValidationError, match="non-finite.*accuracy"):
        evaluate_classifier(
            FixedPredictionModel(), np.zeros((2, 1)), np.array([0, 1])
        )


def test_metric_dictionary_contains_expected_values():
    metrics = ClassificationMetrics(
        accuracy=0.90,
        precision=0.88,
        recall=0.87,
        f1=0.875,
    )

    assert metrics.as_dict() == {
        "accuracy": 0.90,
        "precision": 0.88,
        "recall": 0.87,
        "f1": 0.875,
    }


@pytest.mark.parametrize(
    ("metric_name", "expected"),
    [
        ("accuracy", 0.90),
        ("precision", 0.88),
        ("recall", 0.87),
        ("f1", 0.875),
        (" F1 ", 0.875),
    ],
)
def test_metric_lookup_is_case_and_whitespace_tolerant(
    metric_name,
    expected,
):
    metrics = ClassificationMetrics(
        accuracy=0.90,
        precision=0.88,
        recall=0.87,
        f1=0.875,
    )

    assert metrics.get(metric_name) == expected


def test_invalid_metric_is_rejected():
    metrics = ClassificationMetrics(
        accuracy=0.90,
        precision=0.88,
        recall=0.87,
        f1=0.875,
    )

    with pytest.raises(DataValidationError, match="Unsupported"):
        metrics.get("roc_auc")


def test_regression_metrics_calculation_and_accessors():
    class FixedPredictionModel:
        def predict(self, X):
            return np.array([1.0, 3.0, 2.0, 5.0])

    metrics = evaluate_regressor(
        FixedPredictionModel(),
        np.zeros((4, 1)),
        np.array([1.0, 2.0, 3.0, 4.0]),
    )

    assert isinstance(metrics, RegressionMetrics)
    assert metrics.mae == pytest.approx(0.75)
    assert metrics.rmse == pytest.approx(np.sqrt(0.75))
    assert metrics.r2 == pytest.approx(0.4)
    assert metrics.as_dict() == {"mae": metrics.mae, "rmse": metrics.rmse, "r2": metrics.r2}
    assert metrics.get(" MAE ") == metrics.mae
    assert metrics.get("RmSe") == metrics.rmse
    assert metrics.get("R2") == metrics.r2

    with pytest.raises(DataValidationError, match="Unsupported evaluation metric"):
        metrics.get("mse")


@pytest.mark.parametrize(
    ("X", "y", "message"),
    [
        (np.zeros((2, 1)), np.array([1.0]), "lengths must match"),
        (np.zeros((0, 1)), np.array([]), "empty dataset"),
        (np.zeros((1, 1)), np.array([1.0]), "at least two"),
    ],
    ids=["length-mismatch", "empty", "undefined-r2"],
)
def test_regression_evaluation_rejects_invalid_lengths_and_empty_inputs(X, y, message):
    class FixedPredictionModel:
        def predict(self, X):
            return np.zeros(len(X))

    with pytest.raises(DataValidationError, match=message):
        evaluate_regressor(FixedPredictionModel(), X, y)


def test_regression_evaluation_rejects_nonnumeric_targets():
    class FixedPredictionModel:
        def predict(self, X):
            return np.zeros(len(X))

    with pytest.raises(DataValidationError, match="Regression targets must be numeric"):
        evaluate_regressor(
            FixedPredictionModel(), np.zeros((2, 1)), np.array(["one", "two"])
        )


@pytest.mark.parametrize("invalid_value", [np.nan, np.inf, -np.inf])
def test_regression_evaluation_rejects_non_finite_targets(invalid_value):
    class FixedPredictionModel:
        def predict(self, X):
            return np.zeros(len(X))

    with pytest.raises(DataValidationError, match="Regression targets contain non-finite"):
        evaluate_regressor(
            FixedPredictionModel(),
            np.zeros((2, 1)),
            np.array([1.0, invalid_value]),
        )


@pytest.mark.parametrize("invalid_value", [np.nan, np.inf, -np.inf])
def test_regression_evaluation_rejects_non_finite_predictions(invalid_value):
    class FixedPredictionModel:
        def predict(self, X):
            return np.array([1.0, invalid_value])

    with pytest.raises(DataValidationError, match="Regression predictions contain non-finite"):
        evaluate_regressor(
            FixedPredictionModel(), np.zeros((2, 1)), np.array([1.0, 2.0])
        )


def test_regression_evaluation_rejects_non_finite_calculated_metrics(monkeypatch):
    class FixedPredictionModel:
        def predict(self, X):
            return np.array([1.0, 2.0])

    monkeypatch.setattr(metrics_module, "mean_absolute_error", lambda y, predictions: np.inf)

    with pytest.raises(DataValidationError, match="Regression contain a non-finite"):
        evaluate_regressor(
            FixedPredictionModel(), np.zeros((2, 1)), np.array([1.0, 2.0])
        )


@pytest.mark.parametrize("invalid_value", [np.nan, np.inf, -np.inf])
def test_classification_evaluation_rejects_non_finite_predictions(invalid_value):
    class FixedPredictionModel:
        def predict(self, X):
            return np.array([0.0, invalid_value])

    with pytest.raises(DataValidationError, match="Classification predictions contain"):
        evaluate_classifier(
            FixedPredictionModel(), np.zeros((2, 1)), np.array([0.0, 1.0])
        )


def test_best_model_is_selected_using_validation_metric():
    validation_results = {
        "model_a": ClassificationMetrics(
            accuracy=0.80,
            precision=0.82,
            recall=0.79,
            f1=0.80,
        ),
        "model_b": ClassificationMetrics(
            accuracy=0.91,
            precision=0.89,
            recall=0.90,
            f1=0.895,
        ),
    }

    assert select_best_model(
        validation_results,
        "accuracy",
    ) == "model_b"


def test_best_model_selection_can_use_f1():
    validation_results = {
        "model_a": ClassificationMetrics(
            accuracy=0.90,
            precision=0.70,
            recall=0.80,
            f1=0.85,
        ),
        "model_b": ClassificationMetrics(
            accuracy=0.88,
            precision=0.92,
            recall=0.90,
            f1=0.91,
        ),
    }

    assert select_best_model(
        validation_results,
        "f1",
    ) == "model_b"


def test_empty_validation_results_are_rejected():
    with pytest.raises(DataValidationError, match="no validation"):
        select_best_model({}, "accuracy")


def test_invalid_selection_metric_is_rejected():
    validation_results = {
        "model_a": ClassificationMetrics(
            accuracy=0.90,
            precision=0.90,
            recall=0.90,
            f1=0.90,
        )
    }

    with pytest.raises(DataValidationError, match="Unsupported"):
        select_best_model(validation_results, "roc_auc")


@pytest.mark.parametrize(
    ("metric", "score_a", "score_b", "expected"),
    [
        ("mae", 2.0, 1.0, "model_b"),
        ("rmse", 3.0, 2.0, "model_b"),
        ("r2", 0.9, 0.8, "model_a"),
    ],
)
def test_regression_model_selection_uses_correct_metric_direction(
    metric, score_a, score_b, expected
):
    scores_a = {"mae": 1.0, "rmse": 1.0, "r2": 0.5}
    scores_b = {"mae": 2.0, "rmse": 2.0, "r2": 0.4}
    scores_a[metric] = score_a
    scores_b[metric] = score_b
    validation_results = {
        "model_a": RegressionMetrics(**scores_a),
        "model_b": RegressionMetrics(**scores_b),
    }

    assert select_best_model(validation_results, metric) == expected


def test_model_selection_ties_choose_first_candidate_in_mapping_order():
    tied_metrics = ClassificationMetrics(0.8, 0.8, 0.8, 0.8)

    assert select_best_model({"first": tied_metrics, "second": tied_metrics}, "accuracy") == "first"
    assert select_best_model(
        {
            "first": RegressionMetrics(mae=1.0, rmse=1.0, r2=0.5),
            "second": RegressionMetrics(mae=1.0, rmse=1.0, r2=0.5),
        },
        "mae",
    ) == "first"


@pytest.mark.parametrize("invalid_score", [np.nan, np.inf, -np.inf])
def test_non_finite_validation_scores_are_rejected_before_selection(invalid_score):
    validation_results = {
        "would_otherwise_win": RegressionMetrics(mae=1.0, rmse=1.0, r2=0.9),
        "invalid_score": RegressionMetrics(mae=2.0, rmse=invalid_score, r2=0.5),
    }

    with pytest.raises(DataValidationError, match="non-finite"):
        select_best_model(validation_results, "mae")


def test_full_training_pipeline_returns_best_model(
    preprocessed_classification_data,
    classification_settings,
):
    result = train_models(
        preprocessed_classification_data,
        classification_settings,
    )

    assert result.best_model_name in {
        "logistic_regression",
        "random_forest",
    }

    assert result.best_model is result.trained_models[
        result.best_model_name
    ]

    assert result.best_model_name in result.validation_results

    assert 0.0 <= result.test_metrics.accuracy <= 1.0
    assert 0.0 <= result.test_metrics.precision <= 1.0
    assert 0.0 <= result.test_metrics.recall <= 1.0
    assert 0.0 <= result.test_metrics.f1 <= 1.0


def test_full_regression_training_uses_task_aware_models_and_metrics(
    preprocessed_regression_data, regression_settings
):
    result = train_models(preprocessed_regression_data, regression_settings)

    assert set(result.trained_models) == {"linear_regression", "random_forest"}
    assert isinstance(result.test_metrics, RegressionMetrics)
    assert result.best_model is result.trained_models[result.best_model_name]
    assert set(result.validation_results) == set(result.trained_models)
    assert set(result.test_metrics.as_dict()) == {"mae", "rmse", "r2"}


def test_regression_training_is_deterministic(
    preprocessed_regression_data, regression_settings
):
    first_result = train_models(preprocessed_regression_data, regression_settings)
    second_result = train_models(preprocessed_regression_data, regression_settings)

    assert first_result.best_model_name == second_result.best_model_name
    for model_name in first_result.validation_results:
        for metric_name, value in first_result.validation_results[model_name].as_dict().items():
            assert value == pytest.approx(
                second_result.validation_results[model_name].get(metric_name)
            )
    for metric_name, value in first_result.test_metrics.as_dict().items():
        assert value == pytest.approx(second_result.test_metrics.get(metric_name))


def test_training_lifecycle_keeps_test_data_out_of_selection(
    preprocessed_classification_data, classification_settings, monkeypatch
):
    events = []

    class RecordingModel:
        def __init__(self, name):
            self.name = name

        def fit(self, X, y):
            events.append(("fit", self.name, X, y))
            return self

    models = {name: RecordingModel(name) for name in ("validation_winner", "test_winner")}
    monkeypatch.setattr(trainer_module, "build_classification_models", lambda random_seed: models)

    def evaluator(model, X, y):
        split_name = (
            "validation"
            if X is preprocessed_classification_data.X_validation
            else "test"
            if X is preprocessed_classification_data.X_test
            else "unexpected"
        )
        events.append(("evaluate", model.name, split_name, X, y))
        score = {
            ("validation_winner", "validation"): 0.9,
            ("test_winner", "validation"): 0.8,
            ("validation_winner", "test"): 0.1,
            ("test_winner", "test"): 1.0,
        }[(model.name, split_name)]
        return ClassificationMetrics(score, score, score, score)

    monkeypatch.setattr(trainer_module, "evaluate_classifier", evaluator)
    real_selector = trainer_module.select_best_model

    def selector(validation_results, metric):
        events.append(("select", set(validation_results), metric))
        return real_selector(validation_results, metric)

    monkeypatch.setattr(trainer_module, "select_best_model", selector)

    result = train_models(preprocessed_classification_data, classification_settings)

    assert result.best_model_name == "validation_winner"
    assert [event[0] for event in events] == [
        "fit", "evaluate", "fit", "evaluate", "select", "evaluate"
    ]
    fit_events = [event for event in events if event[0] == "fit"]
    assert all(event[2] is preprocessed_classification_data.X_train for event in fit_events)
    for event in fit_events:
        np.testing.assert_array_equal(event[3], preprocessed_classification_data.y_train.to_numpy())
    validation_evaluations = [
        event for event in events if event[0] == "evaluate" and event[2] == "validation"
    ]
    assert len(validation_evaluations) == 2
    assert all(
        event[3] is preprocessed_classification_data.X_validation
        for event in validation_evaluations
    )
    test_evaluations = [
        event for event in events if event[0] == "evaluate" and event[2] == "test"
    ]
    assert len(test_evaluations) == 1
    assert test_evaluations[0][1] == "validation_winner"
    assert test_evaluations[0][3] is preprocessed_classification_data.X_test
    assert events[4][1] == {"validation_winner", "test_winner"}


def test_failed_candidate_is_excluded_and_all_failed_candidates_raise(
    preprocessed_classification_data, classification_settings, monkeypatch
):
    class Candidate:
        def __init__(self, should_fail=False):
            self.should_fail = should_fail

        def fit(self, X, y):
            if self.should_fail:
                raise ValueError("intentional candidate failure")
            return self

    candidates = {"failed": Candidate(should_fail=True), "successful": Candidate()}
    monkeypatch.setattr(trainer_module, "build_classification_models", lambda random_seed: candidates)
    monkeypatch.setattr(
        trainer_module,
        "evaluate_classifier",
        lambda model, X, y: ClassificationMetrics(0.8, 0.8, 0.8, 0.8),
    )

    result = train_models(preprocessed_classification_data, classification_settings)

    assert set(result.trained_models) == {"successful"}
    assert set(result.validation_results) == {"successful"}
    assert "failed" in result.failed_models

    all_failed = {"failed_a": Candidate(True), "failed_b": Candidate(True)}
    monkeypatch.setattr(trainer_module, "build_classification_models", lambda random_seed: all_failed)

    with pytest.raises(TrainingError, match="All candidate models failed"):
        train_models(preprocessed_classification_data, classification_settings)


def test_unexpected_runtime_error_from_candidate_fit_propagates(
    preprocessed_classification_data, classification_settings, monkeypatch
):
    class UnexpectedFailureCandidate:
        def fit(self, X, y):
            raise RuntimeError("unexpected estimator failure")

    monkeypatch.setattr(
        trainer_module,
        "build_classification_models",
        lambda random_seed: {"unexpected_failure": UnexpectedFailureCandidate()},
    )

    with pytest.raises(RuntimeError, match="unexpected estimator failure"):
        train_models(preprocessed_classification_data, classification_settings)


def test_shared_invalid_evaluation_targets_fail_before_candidate_evaluation(
    preprocessed_regression_data, regression_settings, monkeypatch
):
    invalid_data = replace(
        preprocessed_regression_data,
        y_validation=preprocessed_regression_data.y_validation.copy(),
    )
    invalid_data.y_validation.iloc[0] = np.inf
    builder_calls = []
    evaluator_calls = []
    monkeypatch.setattr(
        trainer_module,
        "build_regression_models",
        lambda random_seed: builder_calls.append(random_seed) or {},
    )
    monkeypatch.setattr(
        trainer_module,
        "evaluate_regressor",
        lambda *args: evaluator_calls.append(args),
    )

    with pytest.raises(DataValidationError, match="Validation regression targets contain non-finite"):
        train_models(invalid_data, regression_settings)

    assert builder_calls == []
    assert evaluator_calls == []


def test_model_specific_prediction_failure_does_not_block_other_candidates(
    preprocessed_classification_data, classification_settings, monkeypatch
):
    class Candidate:
        def __init__(self, prediction_fails=False):
            self.prediction_fails = prediction_fails

        def fit(self, X, y):
            return self

        def predict(self, X):
            if self.prediction_fails:
                raise ValueError("intentional prediction failure")
            return np.zeros(len(X), dtype=int)

    candidates = {"prediction_failure": Candidate(True), "working": Candidate()}
    monkeypatch.setattr(
        trainer_module, "build_classification_models", lambda random_seed: candidates
    )

    result = train_models(preprocessed_classification_data, classification_settings)

    assert set(result.trained_models) == {"working"}
    assert set(result.validation_results) == {"working"}
    assert "prediction_failure" in result.failed_models


def test_all_successful_models_have_validation_results(
    preprocessed_classification_data,
    classification_settings,
):
    result = train_models(
        preprocessed_classification_data,
        classification_settings,
    )

    assert set(result.trained_models) == set(
        result.validation_results
    )


def test_training_is_deterministic(
    preprocessed_classification_data,
    classification_settings,
):
    first_result = train_models(
        preprocessed_classification_data,
        classification_settings,
    )

    second_result = train_models(
        preprocessed_classification_data,
        classification_settings,
    )

    assert first_result.best_model_name == second_result.best_model_name

    assert first_result.validation_results == (
        second_result.validation_results
    )

    assert first_result.test_metrics == second_result.test_metrics


def test_training_rejects_empty_training_data(
    preprocessed_classification_data,
    classification_settings,
):
    invalid_data = replace(
        preprocessed_classification_data,
        X_train=np.empty(
            (
                0,
                preprocessed_classification_data.X_train.shape[1],
            )
        ),
    )

    with pytest.raises(
        DataValidationError,
        match="Training dataset is empty",
    ):
        train_models(
            invalid_data,
            classification_settings,
        )


def test_training_rejects_empty_validation_data(
    preprocessed_classification_data,
    classification_settings,
):
    invalid_data = replace(
        preprocessed_classification_data,
        X_validation=np.empty(
            (
                0,
                preprocessed_classification_data.X_validation.shape[1],
            )
        ),
    )

    with pytest.raises(
        DataValidationError,
        match="Validation dataset is empty",
    ):
        train_models(
            invalid_data,
            classification_settings,
        )


def test_training_rejects_empty_test_data(
    preprocessed_classification_data,
    classification_settings,
):
    invalid_data = replace(
        preprocessed_classification_data,
        X_test=np.empty(
            (
                0,
                preprocessed_classification_data.X_test.shape[1],
            )
        ),
    )

    with pytest.raises(
        DataValidationError,
        match="Test dataset is empty",
    ):
        train_models(
            invalid_data,
            classification_settings,
        )
