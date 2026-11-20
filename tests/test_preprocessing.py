import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from automl.config.settings import Settings
from automl.exceptions import DataValidationError
from automl.preprocessing import (
    preprocess_dataset,
    split_dataset,
    split_features_target,
    transform_features,
)
from automl.preprocessing.pipeline import infer_feature_columns


def _settings() -> Settings:
    return Settings(
        project={"random_seed": 7},
        data={"target_column": "target", "test_size": 0.2, "validation_size": 0.2},
    )


def _classification_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "age": [21, 22, 23, 24, 25, 41, 42, 43, 44, 45],
            "city": [
                "Bangalore",
                "Delhi",
                "Bangalore",
                "Delhi",
                "Bangalore",
                "Bangalore",
                "Delhi",
                "Bangalore",
                "Delhi",
                "Bangalore",
            ],
            "income": [
                30000,
                32000,
                34000,
                36000,
                38000,
                70000,
                72000,
                74000,
                76000,
                78000,
            ],
            "target": ["no"] * 5 + ["yes"] * 5,
        }
    )


def test_feature_target_separation_does_not_modify_original_data_frame():
    data_frame = _classification_frame()
    original = data_frame.copy(deep=True)

    X, y = split_features_target(data_frame, "target")

    assert "target" not in X.columns
    assert y.name == "target"
    pd.testing.assert_frame_equal(data_frame, original)


def test_numerical_and_categorical_features_are_inferred():
    X, _ = split_features_target(_classification_frame(), "target")

    numerical_columns, categorical_columns = infer_feature_columns(X)

    assert numerical_columns == ["age", "income"]
    assert categorical_columns == ["city"]


def test_numerical_feature_preprocessing_scales_training_columns():
    result = preprocess_dataset(_classification_frame(), _settings())
    numerical_count = len(result.feature_metadata.numerical_columns)

    assert np.allclose(result.X_train[:, :numerical_count].mean(axis=0), 0.0)
    assert np.allclose(result.X_train[:, :numerical_count].std(axis=0), 1.0)


def test_categorical_feature_preprocessing_encodes_categories():
    result = preprocess_dataset(_classification_frame(), _settings())

    assert any(
        name.startswith("city_") for name in result.feature_metadata.transformed_feature_names
    )
    assert result.X_train.shape[1] == len(result.feature_metadata.transformed_feature_names)


def test_missing_numerical_values_are_imputed():
    data_frame = _classification_frame()
    data_frame.loc[0, "income"] = np.nan

    result = preprocess_dataset(data_frame, _settings())

    assert not np.isnan(result.X_train).any()
    assert not np.isnan(result.X_validation).any()
    assert not np.isnan(result.X_test).any()


def test_missing_categorical_values_are_imputed_and_encoded():
    data_frame = _classification_frame()
    data_frame.loc[0, "city"] = None

    result = preprocess_dataset(data_frame, _settings())

    assert result.X_train.shape[1] == len(result.feature_metadata.transformed_feature_names)


def test_unseen_categorical_values_do_not_crash_transform():
    result = preprocess_dataset(_classification_frame(), _settings())
    inference_features = pd.DataFrame(
        {
            "age": [33],
            "city": ["Mumbai"],
            "income": [51000],
        }
    )

    transformed = transform_features(result.preprocessor, inference_features)

    assert transformed.shape == (1, len(result.feature_metadata.transformed_feature_names))


def test_train_validation_test_split_sizes_are_configured():
    split = split_dataset(_classification_frame(), _settings())

    assert len(split.X_train) == 6
    assert len(split.X_validation) == 2
    assert len(split.X_test) == 2
    assert len(split.y_train) == 6
    assert len(split.y_validation) == 2
    assert len(split.y_test) == 2


def test_split_is_deterministic_with_same_random_seed():
    first = split_dataset(_classification_frame(), _settings())
    second = split_dataset(_classification_frame(), _settings())

    assert first.X_train.index.tolist() == second.X_train.index.tolist()
    assert first.X_validation.index.tolist() == second.X_validation.index.tolist()
    assert first.X_test.index.tolist() == second.X_test.index.tolist()


def test_classification_split_uses_stratification_where_supported():
    split = split_dataset(_classification_frame(), _settings())

    assert set(split.y_train.unique()) == {"no", "yes"}
    assert set(split.y_validation.unique()) == {"no", "yes"}
    assert set(split.y_test.unique()) == {"no", "yes"}


@pytest.mark.parametrize("label_type", ["string", "float"])
def test_classification_labels_use_stratification_when_feasible(label_type):
    labels = ["majority"] * 80 + ["minority"] * 20
    if label_type == "float":
        labels = [0.0] * 80 + [1.0] * 20
    data_frame = pd.DataFrame({"feature": range(100), "target": labels})
    settings = Settings(
        project={"random_seed": 7},
        training={"task_type": "classification"},
        data={"test_size": 0.2, "validation_size": 0.2},
    )

    split = split_dataset(data_frame, settings)

    for targets in (split.y_train, split.y_validation, split.y_test):
        if label_type == "string":
            expected_counts = {"majority": 48, "minority": 12}
            if len(targets) != 60:
                expected_counts = {"majority": 16, "minority": 4}
        else:
            expected_counts = {0.0: 48, 1.0: 12}
            if len(targets) != 60:
                expected_counts = {0.0: 16, 1.0: 4}
        assert targets.value_counts().to_dict() == expected_counts


def test_regression_integer_targets_are_not_stratified_and_keep_values_and_indexes():
    data_frame = pd.DataFrame(
        {"feature": range(40), "target": [0] * 20 + [1] * 20},
        index=[f"row-{index}" for index in range(40)],
    )
    settings = Settings(
        project={"random_seed": 7},
        training={"task_type": "regression", "metric": "mae"},
        data={"test_size": 0.2, "validation_size": 0.2},
    )

    expected_X_train_validation, expected_X_test, expected_y_train_validation, expected_y_test = (
        train_test_split(
            data_frame.drop(columns=["target"]),
            data_frame["target"],
            test_size=0.2,
            random_state=7,
            stratify=None,
        )
    )
    expected_X_train, expected_X_validation, expected_y_train, expected_y_validation = (
        train_test_split(
            expected_X_train_validation,
            expected_y_train_validation,
            test_size=0.25,
            random_state=7,
            stratify=None,
        )
    )

    split = split_dataset(data_frame, settings)

    assert split.X_train.index.tolist() == expected_X_train.index.tolist()
    assert split.X_validation.index.tolist() == expected_X_validation.index.tolist()
    assert split.X_test.index.tolist() == expected_X_test.index.tolist()
    pd.testing.assert_series_equal(split.y_train, expected_y_train)
    pd.testing.assert_series_equal(split.y_validation, expected_y_validation)
    pd.testing.assert_series_equal(split.y_test, expected_y_test)


@pytest.mark.parametrize(
    "labels",
    [
        ["common"] * 19 + ["rare"],
        ["a", "a", "b", "b", "c", "c"],
    ],
    ids=["rare-class", "too-few-test-rows-for-classes"],
)
def test_classification_uses_non_stratified_fallback_when_stratification_is_infeasible(labels):
    data_frame = pd.DataFrame({"feature": range(len(labels)), "target": labels})
    settings = Settings(
        project={"random_seed": 7},
        data={"test_size": 0.2, "validation_size": 0.2},
    )

    expected_X_train_validation, expected_X_test, expected_y_train_validation, _ = train_test_split(
        data_frame.drop(columns=["target"]),
        data_frame["target"],
        test_size=0.2,
        random_state=7,
        stratify=None,
    )
    expected_X_train, expected_X_validation, _, _ = train_test_split(
        expected_X_train_validation,
        expected_y_train_validation,
        test_size=0.25,
        random_state=7,
        stratify=None,
    )

    split = split_dataset(data_frame, settings)

    assert split.X_train.index.tolist() == expected_X_train.index.tolist()
    assert split.X_validation.index.tolist() == expected_X_validation.index.tolist()
    assert split.X_test.index.tolist() == expected_X_test.index.tolist()


@pytest.mark.parametrize(
    ("include_features", "exclude_features", "expected"),
    [
        (["income", "age"], [], ["age", "income"]),
        (None, ["city"], ["age", "income"]),
        (["age", "city"], ["city"], ["age"]),
        (None, [], ["age", "city", "income"]),
    ],
    ids=["include", "exclude", "exclude-wins", "include-default-all"],
)
def test_feature_selection_preserves_dataframe_order_and_does_not_mutate_input(
    include_features, exclude_features, expected
):
    data_frame = _classification_frame()
    original = data_frame.copy(deep=True)
    settings = Settings(
        data={
            "include_features": include_features,
            "exclude_features": exclude_features,
        }
    )

    split = split_dataset(data_frame, settings)

    assert split.X_train.columns.tolist() == expected
    assert split.X_validation.columns.tolist() == expected
    assert split.X_test.columns.tolist() == expected
    pd.testing.assert_frame_equal(data_frame, original)


@pytest.mark.parametrize(
    ("include_features", "exclude_features", "missing_name"),
    [(["missing"], [], "missing"), (None, ["missing"], "missing")],
    ids=["missing-include", "missing-exclude"],
)
def test_missing_configured_feature_names_are_rejected(
    include_features, exclude_features, missing_name
):
    settings = Settings(
        data={
            "include_features": include_features,
            "exclude_features": exclude_features,
        }
    )

    with pytest.raises(DataValidationError, match=missing_name):
        split_dataset(_classification_frame(), settings)


@pytest.mark.parametrize(
    ("include_features", "exclude_features"),
    [([], []), (["age"], ["age"])],
    ids=["empty-include", "all-included-features-excluded"],
)
def test_empty_feature_selection_is_rejected(include_features, exclude_features):
    settings = Settings(
        data={
            "include_features": include_features,
            "exclude_features": exclude_features,
        }
    )

    with pytest.raises(DataValidationError, match="leaves no features"):
        split_dataset(_classification_frame(), settings)


@pytest.mark.parametrize("task_type", ["classification", "regression"])
def test_missing_targets_are_rejected_for_both_tasks(task_type):
    data_frame = pd.DataFrame({"feature": range(10), "target": [0] * 9 + [np.nan]})
    metric = "mae" if task_type == "regression" else "accuracy"
    settings = Settings(training={"task_type": task_type, "metric": metric})

    with pytest.raises(DataValidationError, match="contains missing values"):
        split_dataset(data_frame, settings)


def test_non_numeric_regression_target_is_rejected():
    data_frame = pd.DataFrame({"feature": range(10), "target": [str(i) for i in range(10)]})
    settings = Settings(training={"task_type": "regression", "metric": "mae"})

    with pytest.raises(DataValidationError, match="must contain numeric values"):
        split_dataset(data_frame, settings)


def test_preprocessing_is_fitted_on_training_data_only():
    data_frame = _classification_frame()
    initial_split = split_dataset(data_frame, _settings())
    holdout_indices = initial_split.X_validation.index.union(initial_split.X_test.index)
    data_frame.loc[holdout_indices, "income"] = 1_000_000
    result = preprocess_dataset(data_frame, _settings())
    numerical_columns = result.feature_metadata.numerical_columns
    split = split_dataset(data_frame, _settings())
    preprocessor = result.preprocessor

    fitted_median = preprocessor.named_transformers_["numerical"].named_steps[
        "imputer"
    ].statistics_[numerical_columns.index("income")]
    assert fitted_median == split.X_train["income"].median()
    assert fitted_median != data_frame["income"].median()


def test_transformed_output_has_expected_dimensions():
    result = preprocess_dataset(_classification_frame(), _settings())
    expected_columns = len(result.feature_metadata.transformed_feature_names)

    assert result.X_train.shape == (len(result.y_train), expected_columns)
    assert result.X_validation.shape == (len(result.y_validation), expected_columns)
    assert result.X_test.shape == (len(result.y_test), expected_columns)


def test_preprocessing_object_can_be_serialized_with_joblib(tmp_path):
    result = preprocess_dataset(_classification_frame(), _settings())
    output_path = tmp_path / "preprocessor.joblib"

    joblib.dump(result.preprocessor, output_path)

    assert output_path.exists()


def test_serialized_preprocessor_can_be_loaded_and_used(tmp_path):
    result = preprocess_dataset(_classification_frame(), _settings())
    output_path = tmp_path / "preprocessor.joblib"
    joblib.dump(result.preprocessor, output_path)
    loaded_preprocessor = joblib.load(output_path)

    transformed = loaded_preprocessor.transform(
        pd.DataFrame({"age": [33], "city": ["Mumbai"], "income": [51000]})
    )

    assert transformed.shape == (1, len(result.feature_metadata.transformed_feature_names))
