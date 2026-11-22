"""Reusable orchestration for the AutoML pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from automl.config.settings import Settings
from automl.data.ingestion import load_csv_data
from automl.data.validation import DataValidationResult, validate_dataset
from automl.exceptions import DataValidationError
from automl.models.trainer import TrainingResult, train_models
from automl.optimization import optimize_models
from automl.preprocessing import PreprocessingResult, preprocess_dataset


@dataclass(frozen=True)
class CandidateReport:
    name: str
    status: str
    metrics: dict[str, float] | None = None
    error: str | None = None


@dataclass(frozen=True)
class RunReport:
    fingerprint: str
    warnings: list[str]
    candidates: list[CandidateReport]
    selected_model: str
    validation_metrics: dict[str, dict[str, float]]
    test_metrics: dict[str, float]

    @classmethod
    def all_candidates_failed(
        cls, fingerprint: str, warnings: list[str], failed_models: dict[str, str]
    ) -> "RunReport":
        return cls(
            fingerprint=fingerprint,
            warnings=list(warnings),
            candidates=[CandidateReport(name, "failed", error=error) for name, error in failed_models.items()],
            selected_model="",
            validation_metrics={},
            test_metrics={},
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "fingerprint": self.fingerprint,
            "warnings": list(self.warnings),
            "candidates": [
                {"name": c.name, "status": c.status, "metrics": c.metrics, "error": c.error}
                for c in self.candidates
            ],
            "selected_model": self.selected_model,
            "validation_metrics": self.validation_metrics,
            "test_metrics": self.test_metrics,
        }


@dataclass(frozen=True)
class PipelineResult:
    """Outputs from validation, preprocessing, and model training."""

    validation: DataValidationResult
    preprocessing: PreprocessingResult
    training: TrainingResult

    @property
    def report(self) -> RunReport:
        candidates = [
            CandidateReport(name, "succeeded", metrics.as_dict())
            for name, metrics in self.training.validation_results.items()
        ]
        candidates.extend(
            CandidateReport(name, "failed", error=error)
            for name, error in self.training.failed_models.items()
        )
        return RunReport(
            fingerprint=self.validation.metadata.fingerprint,
            warnings=list(self.validation.warnings),
            candidates=candidates,
            selected_model=self.training.best_model_name,
            validation_metrics={name: metrics.as_dict() for name, metrics in self.training.validation_results.items()},
            test_metrics=self.training.test_metrics.as_dict(),
        )


def run_automl(
    settings: Settings,
    data_frame: pd.DataFrame | None = None,
    data_path: str | Path | None = None,
) -> PipelineResult:
    """Run the configured AutoML workflow and return each stage's result."""
    if data_frame is not None and data_path is not None:
        raise DataValidationError(
            "Provide either data_frame or data_path, not both"
        )

    if data_frame is None:
        source_path = data_path if data_path is not None else settings.data.input_path
        input_data = load_csv_data(settings, data_path=data_path)
    else:
        source_path = ""
        input_data = data_frame

    validation = validate_dataset(
        data_frame=input_data,
        target_column=settings.target_column,
        source_path=source_path,
        task_type=settings.training.task_type,
    )
    preprocessing = preprocess_dataset(input_data, settings)
    training = (
        optimize_models(preprocessing, settings)
        if settings.optimization.enabled
        else train_models(preprocessing, settings)
    )

    return PipelineResult(
        validation=validation,
        preprocessing=preprocessing,
        training=training,
    )
