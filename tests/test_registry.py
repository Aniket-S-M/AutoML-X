from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from automl.config.settings import Settings
from automl.engine import run_automl
from automl.exceptions import DataValidationError, ModelArtifactError
from automl.registry import ModelBundle, ModelRegistry


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        data={"target_column": "target", "test_size": 0.2, "validation_size": 0.2},
        training={"task_type": "classification", "metric": "f1"},
        model={"artifact_path": tmp_path / "artifacts"},
        registry={"path": tmp_path / "registry"},
    )


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "age": list(range(30, 70)),
            "city": ["North", "South"] * 20,
            "target": ["yes", "no"] * 20,
        }
    )


def _result(settings: Settings):
    return run_automl(settings, data_frame=_frame())


def test_save_load_bundle_preserves_preprocessor_metadata_and_metrics(tmp_path):
    settings = _settings(tmp_path)
    result = _result(settings)
    registry = ModelRegistry(settings)

    saved = registry.save(result)
    loaded = registry.load()

    assert isinstance(loaded, ModelBundle)
    assert loaded.version == "v1"
    assert loaded.model_name == result.training.best_model_name
    assert loaded.feature_metadata == result.preprocessing.feature_metadata
    assert loaded.metadata.fingerprint == result.validation.metadata.fingerprint
    assert loaded.metadata.target_column == "target"
    assert loaded.metadata.task_type == "classification"
    assert loaded.metadata.metric == "f1"
    assert loaded.metadata.validation_metrics == {
        name: metrics.as_dict() for name, metrics in result.training.validation_results.items()
    }
    assert loaded.metadata.test_metrics == result.training.test_metrics.as_dict()
    assert loaded.metadata.created_at
    assert saved.preprocessor is not None
    assert Path(settings.model.artifact_path, saved.model_name, "v1.joblib").is_file()
    assert Path(settings.model.artifact_path, saved.model_name, "v1.json").is_file()


def test_loaded_bundle_predicts_unseen_rows_and_discards_target_column(tmp_path):
    settings = _settings(tmp_path)
    registry = ModelRegistry(settings)
    registry.save(_result(settings))
    loaded = registry.load("v1")

    features = pd.DataFrame({"age": [36, 52], "city": ["East", "West"]})
    predictions = loaded.predict(features)
    with_target = loaded.predict(features.assign(target=["ignored", "ignored"]))

    np.testing.assert_array_equal(predictions, with_target)
    assert len(predictions) == len(features)
    with pytest.raises(DataValidationError, match="missing required columns: city"):
        loaded.predict(pd.DataFrame({"age": [36]}))


def test_registry_versions_active_switch_and_specific_loading(tmp_path):
    settings = _settings(tmp_path)
    registry = ModelRegistry(settings)
    result = _result(settings)
    registry.save(result)
    second = registry.save(result, model_name="alternate_model")

    assert second.version == "v2"
    assert [item["version"] for item in registry.list_versions()] == ["v1", "v2"]
    assert registry.get_active_version() == "v2"
    assert registry.load().model_name == "alternate_model"
    assert registry.load("v1").model_name == result.training.best_model_name

    registry.set_active_version("v1")
    assert registry.get_active_version() == "v1"
    assert registry.load().version == "v1"


def test_registry_rejects_missing_versions_and_missing_active_model(tmp_path):
    registry = ModelRegistry(_settings(tmp_path))
    with pytest.raises(ModelArtifactError, match="No active model version"):
        registry.load()
    with pytest.raises(ModelArtifactError, match="No active model version"):
        registry.get_active_version()
    with pytest.raises(ModelArtifactError, match="Unknown model version"):
        registry.load("v99")
    with pytest.raises(ModelArtifactError, match="Unknown model version"):
        registry.set_active_version("v99")


def test_explicit_versions_are_recorded_and_never_overwritten(tmp_path):
    settings = _settings(tmp_path)
    registry = ModelRegistry(settings)
    result = _result(settings)

    registry.save(result, version="release_2026_1")
    with pytest.raises(ModelArtifactError, match="already exists"):
        registry.save(result, version="release_2026_1")
    assert registry.get_active_version() == "release_2026_1"
