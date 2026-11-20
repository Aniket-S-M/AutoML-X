from pathlib import Path

import pytest
from pydantic import ValidationError

from automl.config.settings import Settings, load_settings


def test_defaults_are_available():
    settings = Settings()

    assert settings.project_name == "automl-pipeline"
    assert settings.random_seed == 42
    assert settings.target_column == "target"
    assert settings.test_size == 0.2
    assert settings.validation_size == 0.2
    assert settings.model_registry_path == Path("models/registry")


def test_config_yaml_loads():
    settings = load_settings("configs/config.yaml")

    assert settings.project.name == "automl-pipeline"
    assert settings.data.input_path == Path("data/raw/dataset.csv")
    assert settings.data.raw_path == Path("data/raw")
    assert settings.optimization.n_trials == 25
    assert settings.monitoring.threshold == 0.1


def test_missing_config_path_uses_defaults(tmp_path):
    settings = load_settings(tmp_path / "missing.yaml")

    assert settings.project_name == "automl-pipeline"
    assert settings.registry.path == Path("models/registry")


def test_invalid_split_size_is_rejected():
    with pytest.raises(ValidationError):
        Settings(data={"test_size": 1.5})


@pytest.mark.parametrize("metric", ["accuracy", "precision", "recall", "f1"])
def test_classification_metrics_are_valid(metric):
    from automl.config.settings import TrainingConfig

    assert TrainingConfig(metric=metric).metric == metric


@pytest.mark.parametrize("metric", ["mae", "rmse", "r2"])
def test_regression_metrics_are_valid(metric):
    from automl.config.settings import TrainingConfig

    assert TrainingConfig(task_type="regression", metric=metric).metric == metric


@pytest.mark.parametrize(
    ("task_type", "metric"),
    [("classification", "rmse"), ("regression", "accuracy")],
)
def test_incompatible_metrics_are_rejected(task_type, metric):
    from automl.config.settings import TrainingConfig

    with pytest.raises(ValidationError):
        TrainingConfig(task_type=task_type, metric=metric)


@pytest.mark.parametrize("metric", [None, 1, 1.5, True, []])
def test_non_string_metrics_are_rejected(metric):
    from automl.config.settings import TrainingConfig

    with pytest.raises(ValidationError):
        TrainingConfig(metric=metric)


def test_metric_is_normalized_before_validation():
    from automl.config.settings import TrainingConfig

    assert TrainingConfig(metric="  F1 ").metric == "f1"


def test_default_task_type_is_classification():
    from automl.config.settings import TrainingConfig

    assert TrainingConfig().task_type == "classification"


def test_feature_selection_configuration():
    settings = Settings(data={"include_features": ["a", "b"], "exclude_features": ["b"]})

    assert settings.data.include_features == ["a", "b"]
    assert settings.data.exclude_features == ["b"]


@pytest.mark.parametrize("field", ["include_features", "exclude_features"])
@pytest.mark.parametrize("names", [["a", "a"], ["a", "  "]])
def test_duplicate_and_blank_feature_names_are_rejected(field, names):
    with pytest.raises(ValidationError):
        Settings(data={field: names})


@pytest.mark.parametrize("field", ["include_features", "exclude_features"])
@pytest.mark.parametrize("name", [" feature", "feature "])
def test_feature_names_with_surrounding_whitespace_are_rejected(field, name):
    with pytest.raises(ValidationError):
        Settings(data={field: [name]})


@pytest.mark.parametrize("field", ["include_features", "exclude_features"])
def test_target_cannot_be_feature(field):
    with pytest.raises(ValidationError):
        Settings(data={field: ["target"]})


@pytest.mark.parametrize("target", ["", "  ", " target", "target "])
def test_invalid_target_column_values_are_rejected(target):
    with pytest.raises(ValidationError):
        Settings(data={"target_column": target})


def test_random_seed_fallback_and_override_including_zero():
    assert Settings(project={"random_seed": 13}).random_seed == 13
    assert Settings(project={"random_seed": 13}, training={"random_seed": 7}).random_seed == 7
    assert Settings(project={"random_seed": 13}, training={"random_seed": 0}).random_seed == 0


def test_negative_project_random_seed_is_rejected():
    with pytest.raises(ValidationError):
        Settings(project={"random_seed": -1})


def test_negative_training_random_seed_is_rejected():
    with pytest.raises(ValidationError):
        Settings(training={"random_seed": -1})
