"""Domain exceptions shared across the AutoML package."""


class AutoMLError(Exception):
    """Base exception for AutoML pipeline errors."""


class ConfigurationError(AutoMLError):
    """Raised when configuration is missing, invalid, or inconsistent."""


class DataValidationError(AutoMLError):
    """Raised when input data does not satisfy the expected contract."""


class ModelArtifactError(AutoMLError):
    """Raised when a model artifact cannot be read, written, or validated."""


class TrainingError(AutoMLError):
    """Raised when model training cannot complete successfully."""


class AllCandidatesFailedError(TrainingError):
    """Raised when no candidate can produce validation metrics."""

    def __init__(self, failed_models: dict[str, str]):
        self.failed_models = dict(failed_models)
        details = "; ".join(f"{name}: {error}" for name, error in failed_models.items())
        super().__init__("All candidate models failed during training/evaluation" + (f": {details}" if details else ""))
