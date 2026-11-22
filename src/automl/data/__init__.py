"""Data ingestion and validation contracts."""

from automl.data.ingestion import load_csv_data
from automl.data.profiling import DataProfile, profile_dataset
from automl.data.validation import DataMetadata, DataValidationResult, validate_dataset

__all__ = [
    "DataMetadata",
    "DataValidationResult",
    "load_csv_data",
    "DataProfile",
    "profile_dataset",
    "validate_dataset",
]
