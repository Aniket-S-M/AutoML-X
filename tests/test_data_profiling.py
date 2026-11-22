import pandas as pd

from automl.data.profiling import profile_dataset


def test_profile_numeric_categorical_missing_imbalanced_zero_constant_and_outlier():
    frame = pd.DataFrame({
        "mostly_zero": [0, 0, 0, 0, 1, 0, 0, 0, 0, 100],
        "constant": [7] * 10,
        "category": ["a"] * 9 + [None],
        "target": ["yes"] * 9 + ["no"],
    })
    profile = profile_dataset(frame, "target", "classification")

    assert profile.row_count == 10
    assert profile.columns["mostly_zero"]["mean"] is not None
    assert profile.columns["mostly_zero"]["outlier_count_iqr"] >= 1
    assert profile.columns["category"]["missing_count"] == 1
    assert profile.columns["constant"]["constant"]
    assert profile.plot_data["category"]["kind"] == "categorical"
    assert profile.plot_data["mostly_zero"]["kind"] == "histogram"
    assert profile.target["task_type"] == "classification"
    assert any("zero-heavy" in warning for warning in profile.warnings)
    assert any("imbalanced" in warning for warning in profile.warnings)
    assert any("IQR-rule outlier" in warning for warning in profile.warnings)


def test_profile_regression_target_and_numeric_correlations():
    frame = pd.DataFrame({"x": [1, 2, 3, 4], "y": [2.0, 4.0, 6.0, 8.0]})
    profile = profile_dataset(frame, "y", "regression")

    assert profile.target["task_type"] == "regression"
    assert profile.target["mean"] == 5.0
    assert profile.correlations["x"]["y"] == 1.0
    assert "histogram" in profile.target


def test_profile_reports_duplicates_and_is_json_friendly():
    profile = profile_dataset(pd.DataFrame({"x": [1, 1], "label": ["a", "a"]}), "label", "classification")
    as_dict = profile.as_dict()
    assert any("duplicate rows" in warning for warning in profile.warnings)
    assert as_dict["columns"]["x"]["q1"] == 1.0
