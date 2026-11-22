"""Tests for reusable end-to-end AutoML engine orchestration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import automl.engine as engine_module
from automl import PipelineResult, run_automl
from automl.engine import RunReport
from automl.config.settings import Settings
from automl.data.validation import DataValidationResult
from automl.exceptions import DataValidationError
from automl.models.trainer import TrainingResult
from automl.preprocessing import PreprocessingResult


def _classification_settings(input_path: str | Path = "unused.csv") -> Settings:
    return Settings(
        data={
            "input_path": input_path,
            "target_column": "target",
            "test_size": 0.2,
            "validation_size": 0.2,
        },
        training={"task_type": "classification", "metric": "accuracy"},
    )


def _classification_frame(rows_per_class: int = 60) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "feature": np.arange(rows_per_class * 2, dtype=float),
            "target": ["no"] * rows_per_class + ["yes"] * rows_per_class,
        }
    )


def _regression_settings() -> Settings:
    return Settings(
        data={"target_column": "target", "test_size": 0.2, "validation_size": 0.2},
        training={"task_type": "regression", "metric": "mae"},
    )


def _regression_frame(row_count: int = 100) -> pd.DataFrame:
    feature = np.linspace(-3.0, 3.0, row_count)
    return pd.DataFrame({"feature": feature, "target": 2.5 * feature + 0.1})


def test_complete_classification_workflow_returns_structured_result():
    result = run_automl(_classification_settings(), data_frame=_classification_frame())

    assert isinstance(result, PipelineResult)
    assert isinstance(result.validation, DataValidationResult)
    assert isinstance(result.preprocessing, PreprocessingResult)
    assert isinstance(result.training, TrainingResult)
    assert result.training.best_model_name in result.training.validation_results
    assert result.validation.metadata.row_count == 120


def test_complete_regression_workflow_uses_configured_task():
    result = run_automl(_regression_settings(), data_frame=_regression_frame())

    assert isinstance(result, PipelineResult)
    assert isinstance(result.preprocessing, PreprocessingResult)
    assert isinstance(result.training, TrainingResult)
    assert set(result.training.test_metrics.as_dict()) == {"mae", "rmse", "r2"}
    assert not any("highly imbalanced" in warning for warning in result.validation.warnings)


def test_engine_loads_csv_using_configured_path(tmp_path):
    csv_path = tmp_path / "configured.csv"
    _classification_frame().to_csv(csv_path, index=False)

    result = run_automl(_classification_settings(csv_path))

    assert result.validation.metadata.source_path == str(csv_path)
    assert result.validation.metadata.row_count == 120


def test_engine_loads_csv_using_custom_path_override(tmp_path):
    configured_path = tmp_path / "configured.csv"
    custom_path = tmp_path / "custom.csv"
    _classification_frame().to_csv(configured_path, index=False)
    custom_frame = _classification_frame(rows_per_class=40)
    custom_frame.to_csv(custom_path, index=False)

    result = run_automl(_classification_settings(configured_path), data_path=custom_path)

    assert result.validation.metadata.source_path == str(custom_path)
    assert result.validation.metadata.row_count == 80


def test_direct_dataframe_input_does_not_mutate_caller_data():
    data_frame = _classification_frame()
    original = data_frame.copy(deep=True)

    result = run_automl(_classification_settings(), data_frame=data_frame)

    assert result.validation.metadata.source_path == ""
    pd.testing.assert_frame_equal(data_frame, original)


def test_engine_rejects_ambiguous_dataframe_and_path_inputs():
    with pytest.raises(DataValidationError, match="either data_frame or data_path"):
        run_automl(
            _classification_settings(),
            data_frame=_classification_frame(),
            data_path="dataset.csv",
        )


def test_engine_propagates_invalid_dataset_error():
    invalid_data = pd.DataFrame({"feature": [1.0, 2.0, 3.0]})

    with pytest.raises(DataValidationError, match="target column is missing"):
        run_automl(_classification_settings(), data_frame=invalid_data)


def test_engine_runs_components_in_validation_preprocessing_training_order(monkeypatch):
    events = []
    validation_result = object()
    preprocessing_result = object()
    training_result = object()

    def validate(**kwargs):
        events.append("validation")
        return validation_result

    def preprocess(data_frame, settings):
        events.append("preprocessing")
        return preprocessing_result

    def train(preprocessed_data, settings):
        events.append("training")
        assert preprocessed_data is preprocessing_result
        return training_result

    monkeypatch.setattr(engine_module, "validate_dataset", validate)
    monkeypatch.setattr(engine_module, "preprocess_dataset", preprocess)
    monkeypatch.setattr(engine_module, "train_models", train)

    result = run_automl(_classification_settings(), data_frame=_classification_frame())

    assert events == ["validation", "preprocessing", "training"]
    assert result.validation is validation_result
    assert result.preprocessing is preprocessing_result
    assert result.training is training_result


def test_pipeline_report_is_serializable_and_includes_candidate_statuses():
    result = run_automl(_classification_settings(), data_frame=_classification_frame())
    report = result.report.as_dict()

    assert report["fingerprint"] == result.validation.metadata.fingerprint
    assert report["warnings"] == result.validation.warnings
    assert report["selected_model"] == result.training.best_model_name
    assert report["test_metrics"] == result.training.test_metrics.as_dict()
    candidates = {item["name"]: item for item in report["candidates"]}
    assert set(candidates) == set(result.training.validation_results) | set(result.training.failed_models)
    for name, item in candidates.items():
        if name in result.training.failed_models:
            assert item["status"] == "failed" and item["error"]
        else:
            assert item["status"] == "succeeded"
            assert item["metrics"] == result.training.validation_results[name].as_dict()
    assert "preprocessing" not in report


def test_all_candidates_failed_report_has_standard_failure_status():
    report = RunReport.all_candidates_failed(
        "data-fingerprint", ["validation warning"], {"logistic_regression": "fit error"}
    ).as_dict()

    assert report["selected_model"] == ""
    assert report["validation_metrics"] == {}
    assert report["test_metrics"] == {}
    assert report["candidates"] == [{
        "name": "logistic_regression",
        "status": "failed",
        "metrics": None,
        "error": "fit error",
    }]
