"""Reference statistics and Population Stability Index drift comparisons."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

from automl.config.settings import Settings
from automl.exceptions import DataValidationError
from automl.preprocessing.pipeline import FeatureMetadata


_EPSILON = 1e-6


@dataclass(frozen=True)
class FeatureReference:
    """Reference distribution for one raw input feature."""

    name: str
    kind: str
    proportions: list[float]
    categories: list[str] | None = None
    bin_edges: list[float] | None = None
    summary: dict[str, float | None] | None = None


@dataclass(frozen=True)
class ReferenceBaseline:
    """Reference feature distributions used for repeatable drift checks."""

    row_count: int
    features: dict[str, FeatureReference]
    fingerprint: str | None = None
    model_version: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FeatureDrift:
    """Drift score and threshold result for one feature."""

    kind: str
    score: float
    drifted: bool

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DriftResult:
    """Serializable aggregate drift evaluation."""

    drift_detected: bool
    threshold: float
    max_drift_score: float
    drifted_features: list[str]
    features: dict[str, FeatureDrift]

    def as_dict(self) -> dict[str, Any]:
        return {
            "drift_detected": self.drift_detected,
            "threshold": self.threshold,
            "max_drift_score": self.max_drift_score,
            "drifted_features": list(self.drifted_features),
            "features": {name: score.as_dict() for name, score in self.features.items()},
        }


def build_reference_baseline(
    reference_data: pd.DataFrame,
    *,
    settings: Settings | None = None,
    feature_metadata: FeatureMetadata | None = None,
    target_column: str | None = None,
    fingerprint: str | None = None,
    model_version: str | None = None,
    bins: int = 10,
) -> ReferenceBaseline:
    """Build fixed feature distributions from reference/training rows.

    When supplied, ``feature_metadata`` controls feature types and columns.
    Otherwise Settings include/exclude features are applied and types are
    inferred from the selected DataFrame. The target column is always excluded.
    """
    if not isinstance(reference_data, pd.DataFrame) or reference_data.empty:
        raise DataValidationError("Reference data must be a non-empty DataFrame")
    if bins < 1:
        raise ValueError("bins must be at least 1")

    target = target_column or (settings.target_column if settings else None)
    if feature_metadata is not None:
        numeric_names = list(feature_metadata.numerical_columns)
        categorical_names = list(feature_metadata.categorical_columns)
        names = numeric_names + categorical_names
    else:
        include = settings.data.include_features if settings else None
        exclude = set(settings.data.exclude_features if settings else [])
        names = [
            str(column)
            for column in reference_data.columns
            if column != target and (include is None or column in include) and column not in exclude
        ]
        numeric_names = [name for name in names if is_numeric_dtype(reference_data[name])]
        categorical_names = [name for name in names if name not in numeric_names]

    names = [name for name in names if name != target]
    numeric_names = [name for name in numeric_names if name in names]
    categorical_names = [name for name in categorical_names if name in names]
    if not names:
        raise DataValidationError("No feature columns are available for drift monitoring")
    missing = [name for name in names if name not in reference_data.columns]
    if missing:
        raise DataValidationError("Reference data is missing required feature columns: " + ", ".join(missing))

    features: dict[str, FeatureReference] = {}
    for name in names:
        if name in numeric_names:
            features[name] = _build_numeric_reference(name, reference_data[name], bins)
        elif name in categorical_names:
            features[name] = _build_categorical_reference(name, reference_data[name])
        else:
            raise DataValidationError(f"Feature type is not defined for: {name}")

    return ReferenceBaseline(
        row_count=len(reference_data),
        features=features,
        fingerprint=fingerprint,
        model_version=model_version,
    )


def compare_drift(
    baseline: ReferenceBaseline,
    incoming_data: pd.DataFrame,
    settings: Settings,
    *,
    threshold: float | None = None,
) -> DriftResult:
    """Compare incoming features with the reference baseline using PSI.

    Drift is flagged when a feature's Population Stability Index (PSI) is
    strictly greater than the explicit threshold or
    ``settings.monitoring.threshold``. Unseen categorical values share a
    dedicated bucket. Missing values are also represented as a distribution
    bucket; an all-missing incoming feature is rejected as unusable input.
    """
    if not isinstance(incoming_data, pd.DataFrame) or incoming_data.empty:
        raise DataValidationError("Incoming data must be a non-empty DataFrame")
    selected_threshold = settings.monitoring.threshold if threshold is None else threshold
    _validate_threshold(selected_threshold)

    required = list(baseline.features)
    missing = [name for name in required if name not in incoming_data.columns]
    if missing:
        raise DataValidationError("Incoming data is missing required feature columns: " + ", ".join(missing))

    details: dict[str, FeatureDrift] = {}
    for name, reference in baseline.features.items():
        incoming = incoming_data[name]
        if incoming.isna().all():
            raise DataValidationError(f"Incoming feature contains only missing values: {name}")
        if reference.kind == "numerical":
            observed = _numeric_proportions(incoming, reference.bin_edges or [])
        else:
            observed = _categorical_proportions(incoming, reference.categories or [])
        score = _psi(reference.proportions, observed)
        details[name] = FeatureDrift(
            kind=reference.kind,
            score=score,
            drifted=score > selected_threshold,
        )

    drifted = [name for name, detail in details.items() if detail.drifted]
    maximum = max((detail.score for detail in details.values()), default=0.0)
    return DriftResult(
        drift_detected=bool(drifted),
        threshold=float(selected_threshold),
        max_drift_score=float(maximum),
        drifted_features=drifted,
        features=details,
    )


def _build_numeric_reference(name: str, series: pd.Series, bins: int) -> FeatureReference:
    numeric = _numeric_values(series, name, "Reference")
    if numeric.size == 0:
        raise DataValidationError(f"Reference feature contains only missing values: {name}")
    minimum, maximum = float(numeric.min()), float(numeric.max())
    if minimum == maximum:
        # Keep constant reference columns usable: the center bin captures the
        # reference value, while values outside this tiny range enter overflow
        # buckets and can still produce a meaningful PSI score.
        margin = max(abs(minimum) * 1e-9, 1e-9)
        edges = np.linspace(minimum - margin, maximum + margin, bins + 1)
    else:
        edges = np.linspace(minimum, maximum, bins + 1)
    proportions = _numeric_proportions(series, edges.tolist())
    quantiles = np.quantile(numeric, [0.25, 0.5, 0.75])
    summary = {
        "mean": float(numeric.mean()),
        "std": float(numeric.std()) if numeric.size > 1 else 0.0,
        "min": minimum,
        "q1": float(quantiles[0]),
        "median": float(quantiles[1]),
        "q3": float(quantiles[2]),
        "max": maximum,
    }
    return FeatureReference(
        name=name,
        kind="numerical",
        proportions=proportions,
        bin_edges=[float(edge) for edge in edges],
        summary=summary,
    )


def _build_categorical_reference(name: str, series: pd.Series) -> FeatureReference:
    observed = series.dropna().map(str)
    if observed.empty:
        raise DataValidationError(f"Reference feature contains only missing values: {name}")
    categories = sorted(observed.unique().tolist())
    proportions = _categorical_proportions(series, categories)
    return FeatureReference(
        name=name,
        kind="categorical",
        proportions=proportions,
        categories=categories,
    )


def _numeric_proportions(series: pd.Series, edges: list[float]) -> list[float]:
    numeric = _numeric_values(series, str(series.name), "Incoming")
    if numeric.size == 0:
        raise DataValidationError(f"Incoming feature contains only missing values: {series.name}")
    edge_array = np.asarray(edges, dtype=float)
    below = int((numeric < edge_array[0]).sum())
    above = int((numeric > edge_array[-1]).sum())
    inside = numeric[(numeric >= edge_array[0]) & (numeric <= edge_array[-1])]
    counts, _ = np.histogram(inside, bins=edge_array)
    missing = int(series.isna().sum())
    all_counts = np.concatenate(([below], counts, [above, missing])).astype(float)
    return (all_counts / len(series)).tolist()


def _categorical_proportions(series: pd.Series, categories: list[str]) -> list[float]:
    known = set(categories)
    observed = series.dropna().map(str)
    counts = [int((observed == category).sum()) for category in categories]
    unseen = int((~observed.isin(known)).sum())
    missing = int(series.isna().sum())
    all_counts = np.asarray(counts + [unseen, missing], dtype=float)
    return (all_counts / len(series)).tolist()


def _numeric_values(series: pd.Series, name: str, label: str) -> np.ndarray:
    try:
        values = pd.to_numeric(series.dropna(), errors="raise").to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise DataValidationError(f"{label} numerical feature contains non-numeric values: {name}") from exc
    if not np.isfinite(values).all():
        raise DataValidationError(f"{label} numerical feature contains non-finite values: {name}")
    return values


def _psi(reference: list[float], observed: list[float]) -> float:
    expected = np.asarray(reference, dtype=float)
    actual = np.asarray(observed, dtype=float)
    if expected.shape != actual.shape:
        raise ValueError("Reference and incoming distributions have incompatible shapes")
    expected = np.clip(expected, _EPSILON, None)
    actual = np.clip(actual, _EPSILON, None)
    expected /= expected.sum()
    actual /= actual.sum()
    return max(float(np.sum((actual - expected) * np.log(actual / expected))), 0.0)


def _validate_threshold(threshold: float) -> None:
    try:
        valid = np.isfinite(threshold) and threshold > 0
    except TypeError:
        valid = False
    if not valid:
        raise ValueError("Drift threshold must be a finite positive number")
