import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from automl.config.settings import Settings
from automl.exceptions import DataValidationError
from automl.monitoring import build_reference_baseline, compare_drift
from automl.preprocessing import FeatureMetadata


def _settings(threshold=0.1, **data):
    return Settings(monitoring={"threshold": threshold}, data=data)


def _reference_frame():
    return pd.DataFrame(
        {
            "numeric": np.arange(100, dtype=float),
            "category": ["a", "b"] * 50,
            "target": ["yes", "no"] * 50,
        }
    )


def test_identical_and_similar_distributions_have_low_drift():
    settings = _settings()
    reference = _reference_frame()
    baseline = build_reference_baseline(
        reference,
        settings=settings,
        feature_metadata=FeatureMetadata(["numeric"], ["category"], []),
        fingerprint="data-hash",
        model_version="v3",
    )

    identical = compare_drift(baseline, reference, settings)
    similar = compare_drift(
        baseline,
        pd.DataFrame(
            {
                "numeric": np.arange(100, dtype=float) + 0.01,
                "category": ["a"] * 51 + ["b"] * 49,
                "target": ["ignored"] * 100,
            }
        ),
        settings,
    )

    assert baseline.fingerprint == "data-hash"
    assert baseline.model_version == "v3"
    assert list(baseline.features) == ["numeric", "category"]
    assert identical.drift_detected is False
    assert identical.max_drift_score == pytest.approx(0.0)
    assert similar.drift_detected is False
    assert similar.max_drift_score < settings.monitoring.threshold


def test_shifted_numeric_and_categorical_features_exceed_threshold():
    settings = _settings(threshold=0.1)
    baseline = build_reference_baseline(_reference_frame(), settings=settings)
    incoming = pd.DataFrame(
        {"numeric": np.arange(100, dtype=float) + 1000, "category": ["new"] * 100}
    )

    result = compare_drift(baseline, incoming, settings)

    assert result.drift_detected is True
    assert result.threshold == 0.1
    assert set(result.drifted_features) == {"numeric", "category"}
    assert result.features["numeric"].score > 0.1
    assert result.features["category"].score > 0.1
    assert result.max_drift_score == max(item.score for item in result.features.values())
    assert result.as_dict()["drift_detected"] is True


def test_zero_variance_numeric_reference_is_supported_and_detects_shift():
    settings = _settings()
    baseline = build_reference_baseline(
        pd.DataFrame({"constant": [2.0] * 30}), settings=settings
    )

    same = compare_drift(baseline, pd.DataFrame({"constant": [2.0] * 10}), settings)
    shifted = compare_drift(baseline, pd.DataFrame({"constant": [5.0] * 10}), settings)

    assert same.drift_detected is False
    assert shifted.drift_detected is True
    assert shifted.drifted_features == ["constant"]


def test_sparse_missing_values_are_tracked_in_distribution():
    settings = _settings()
    baseline = build_reference_baseline(
        pd.DataFrame({"sparse": [1.0, 2.0, np.nan, np.nan]}), settings=settings
    )
    result = compare_drift(
        baseline, pd.DataFrame({"sparse": [1.0, 1.0, 2.0, np.nan]}), settings
    )

    assert result.features["sparse"].kind == "numerical"
    assert result.features["sparse"].score > 0


def test_empty_incoming_and_missing_required_features_raise_domain_errors():
    settings = _settings()
    baseline = build_reference_baseline(_reference_frame(), settings=settings)

    with pytest.raises(DataValidationError, match="non-empty DataFrame"):
        compare_drift(baseline, pd.DataFrame(columns=["numeric", "category"]), settings)
    with pytest.raises(DataValidationError, match="missing required feature columns: category"):
        compare_drift(baseline, pd.DataFrame({"numeric": [1.0]}), settings)


def test_all_nan_reference_or_incoming_feature_raises_domain_error():
    settings = _settings()
    with pytest.raises(DataValidationError, match="only missing values: feature"):
        build_reference_baseline(pd.DataFrame({"feature": [np.nan, np.nan]}), settings=settings)

    baseline = build_reference_baseline(pd.DataFrame({"feature": [1.0, 2.0]}), settings=settings)
    with pytest.raises(DataValidationError, match="only missing values: feature"):
        compare_drift(baseline, pd.DataFrame({"feature": [np.nan]}), settings)


@pytest.mark.parametrize("threshold", [-0.1, 0.0, np.nan, np.inf])
def test_invalid_explicit_threshold_is_rejected(threshold):
    settings = _settings()
    baseline = build_reference_baseline(pd.DataFrame({"feature": [1.0, 2.0]}), settings=settings)
    with pytest.raises(ValueError, match="finite positive"):
        compare_drift(baseline, pd.DataFrame({"feature": [1.0]}), settings, threshold=threshold)


def test_invalid_configured_threshold_is_rejected_by_settings():
    with pytest.raises(ValidationError):
        Settings(monitoring={"threshold": -0.1})
    with pytest.raises(ValidationError):
        Settings(monitoring={"threshold": 0.0})
