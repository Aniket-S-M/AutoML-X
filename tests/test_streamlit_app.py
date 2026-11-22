from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from app.prediction_helpers import (
    build_single_feature_frame,
    compare_feature_schema,
    list_registered_versions,
    load_registered_bundle,
    predict_with_bundle,
    preferred_registered_version,
    save_pipeline_result,
)
from automl.config.settings import Settings
from automl.engine import run_automl
from automl.registry import ModelRegistry


def _prediction_settings(tmp_path):
    return Settings(
        data={"target_column": "target", "test_size": 0.2, "validation_size": 0.2},
        training={"task_type": "classification", "metric": "f1"},
        model={"artifact_path": tmp_path / "artifacts"},
        registry={"path": tmp_path / "registry"},
    )


def _trained_result(settings):
    frame = pd.DataFrame(
        {
            "age": list(range(30, 70)),
            "city": ["North", "South"] * 20,
            "target": ["yes", "no"] * 20,
        }
    )
    return run_automl(settings, data_frame=frame)


def _write_registry_config(tmp_path):
    config_path = tmp_path / "automl.yaml"
    config_path.write_text(
        "model:\n  artifact_path: '" + str(tmp_path / "artifacts") + "'\n"
        "registry:\n  path: '" + str(tmp_path / "registry") + "'\n",
        encoding="utf-8",
    )
    return config_path

def test_streamlit_app_smoke_without_uploaded_file():
    app = AppTest.from_file(Path(__file__).parents[1] / "app" / "streamlit_app.py").run()

    assert not app.exception
    assert app.title[0].value == "🤖 AutoML-X"
    assert any("Upload a CSV file" in element.value for element in app.info)


def test_classification_shows_regression_hint_for_continuous_numeric_target():
    app = AppTest.from_file(Path(__file__).parents[1] / "app" / "streamlit_app.py").run()
    rows = ["target,feature"] + [f"{index + 0.25},{index % 3}" for index in range(30)]
    app.file_uploader[0].set_value(("continuous.csv", "\n".join(rows).encode(), "text/csv")).run()

    assert not app.exception
    assert any(
        "switch Task type to `regression`" in warning.value
        for warning in app.warning
    )


def test_prediction_helpers_list_and_load_registered_versions(tmp_path):
    settings = _prediction_settings(tmp_path)
    registry = ModelRegistry(settings)

    assert list_registered_versions(registry) == ([], None)
    registry.save(_trained_result(settings))

    versions, active = list_registered_versions(registry)
    bundle = load_registered_bundle(registry, active)
    assert versions == ["v1"]
    assert active == "v1"
    assert bundle.version == "v1"


def test_prediction_helpers_build_single_row_and_predict_unseen_input(tmp_path):
    settings = _prediction_settings(tmp_path)
    registry = ModelRegistry(settings)
    registry.save(_trained_result(settings))
    bundle = load_registered_bundle(registry, "v1")
    values = {"age": 42, "city": "Unseen City"}

    features = build_single_feature_frame(bundle.feature_metadata, values)
    output = predict_with_bundle(bundle, features)

    assert list(features.columns) == ["age", "city"]
    assert features.iloc[0].to_dict() == values
    assert len(output.predictions) == 1
    assert output.predictions[0] in {"yes", "no"}
    assert output.probabilities is not None
    assert np.isclose(output.probabilities.iloc[0].sum(), 1.0)


def test_saving_current_pipeline_result_creates_next_registry_version(tmp_path):
    settings = _prediction_settings(tmp_path)
    registry = ModelRegistry(settings)
    result = _trained_result(settings)
    first = save_pipeline_result(registry, result)
    second = save_pipeline_result(registry, result)

    assert first.version == "v1"
    assert second.version == "v2"
    assert registry.get_active_version() == "v2"
    assert [entry["version"] for entry in registry.list_versions()] == ["v1", "v2"]
    loaded = registry.load("v2")
    assert loaded.metadata.fingerprint == result.validation.metadata.fingerprint
    assert loaded.feature_metadata == result.preprocessing.feature_metadata


def test_feature_schema_comparison_ignores_target_and_reports_differences(tmp_path):
    result = _trained_result(_prediction_settings(tmp_path))
    expected = (
        result.preprocessing.feature_metadata.numerical_columns
        + result.preprocessing.feature_metadata.categorical_columns
    )

    matching = compare_feature_schema(expected, ["target", "age", "city"], target_column="target")
    mismatched = compare_feature_schema(
        expected, ["target", "age", "blood_pressure"], target_column="target"
    )

    assert matching.matches
    assert not mismatched.matches
    assert mismatched.missing_features == ["city"]
    assert mismatched.additional_features == ["blood_pressure"]


def test_prediction_ui_warns_when_uploaded_dataset_schema_differs(tmp_path, monkeypatch):
    settings = _prediction_settings(tmp_path)
    ModelRegistry(settings).save(_trained_result(settings))
    monkeypatch.setenv("AUTOML_CONFIG_PATH", str(_write_registry_config(tmp_path)))
    app = AppTest.from_file(Path(__file__).parents[1] / "app" / "streamlit_app.py").run()
    rows = ["target,blood_pressure"] + [
        f"{label},{index}" for index, label in enumerate(["yes", "no"] * 20)
    ]
    app.file_uploader[0].set_value(
        ("different_dataset.csv", "\n".join(rows).encode(), "text/csv")
    ).run()

    assert not app.exception
    assert any("Feature schema mismatch for saved version v1" in item.value for item in app.warning)
    assert any("Model expects: age, city" in item.value for item in app.caption)


def test_preferred_registered_version_uses_valid_active_or_first_available():
    assert preferred_registered_version(["v1", "v2"], "v2") == "v2"
    assert preferred_registered_version(["v1", "v2"], "missing") == "v1"
    assert preferred_registered_version([], None) is None


def test_ui_save_action_creates_and_selects_next_version(tmp_path, monkeypatch):
    settings = _prediction_settings(tmp_path)
    registry = ModelRegistry(settings)
    registry.save(_trained_result(settings))
    monkeypatch.setenv("AUTOML_CONFIG_PATH", str(_write_registry_config(tmp_path)))
    app = AppTest.from_file(Path(__file__).parents[1] / "app" / "streamlit_app.py").run()
    rows = ["target,age,city"] + [
        f"{label},{30 + index},city-{index % 2}"
        for index, label in enumerate(["yes", "no"] * 20)
    ]
    app.file_uploader[0].set_value(
        ("training.csv", "\n".join(rows).encode(), "text/csv")
    ).run()

    run_button = next(button for button in app.button if button.label.startswith("🚀 Run AutoML"))
    app = run_button.click().run(timeout=30)
    assert not app.exception
    assert app.session_state["automl_result"] is not None

    app = app.button(key="save_trained_model_to_registry").click().run(timeout=30)

    assert not app.exception
    assert [entry["version"] for entry in registry.list_versions()] == ["v1", "v2"]
    assert app.selectbox(key="prediction_model_version").value == "v2"


def test_empty_registry_app_state_message_is_clear_and_uses_tmp_path(tmp_path, monkeypatch):
    config_path = tmp_path / "automl.yaml"
    config_path.write_text(
        "model:\n  artifact_path: '" + str(tmp_path / "artifacts") + "'\n"
        "registry:\n  path: '" + str(tmp_path / "registry") + "'\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("AUTOML_CONFIG_PATH", str(config_path))
    app = AppTest.from_file(Path(__file__).parents[1] / "app" / "streamlit_app.py").run()

    assert not app.exception
    assert any("No saved model bundle is available yet" in item.value for item in app.info)
    assert not (tmp_path / "registry").exists()


def test_prediction_ui_loads_registered_version_without_training_upload(tmp_path, monkeypatch):
    settings = _prediction_settings(tmp_path)
    ModelRegistry(settings).save(_trained_result(settings))
    config_path = tmp_path / "automl.yaml"
    config_path.write_text(
        "model:\n  artifact_path: '" + str(tmp_path / "artifacts") + "'\n"
        "registry:\n  path: '" + str(tmp_path / "registry") + "'\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("AUTOML_CONFIG_PATH", str(config_path))

    app = AppTest.from_file(Path(__file__).parents[1] / "app" / "streamlit_app.py").run()

    assert not app.exception
    assert app.selectbox(key="prediction_model_version").value == "v1"
    assert app.number_input(key="prediction_v1_age") is not None
    assert app.text_input(key="prediction_v1_city") is not None
