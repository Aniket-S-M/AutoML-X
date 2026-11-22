"""Streamlit rendering for prediction from registered model bundles."""

import pandas as pd
import streamlit as st

from automl.config.settings import Settings
from automl.engine import PipelineResult
from automl.registry import ModelRegistry
from app.prediction_helpers import (
    build_single_feature_frame,
    compare_feature_schema,
    list_registered_versions,
    load_registered_bundle,
    predict_with_bundle,
    preferred_registered_version,
    save_pipeline_result,
)


def render_prediction_section(
    settings: Settings,
    prediction_result: PipelineResult | None = None,
    dataset_columns: list[str] | tuple[str, ...] | None = None,
    dataset_target_column: str | None = None,
) -> None:
    """Render saved-model selection, single-row entry, and batch prediction."""
    st.header("Prediction on New Inputs")
    try:
        registry = ModelRegistry(settings)
        registered_versions, active_version = list_registered_versions(registry)
    except Exception as exc:
        registry_error = exc
        registered_versions, active_version = [], None
    else:
        registry_error = None

    if registry_error is not None:
        st.error(f"Could not read the saved model registry: {registry_error}")
    elif not registered_versions:
        st.info(
            "No saved model bundle is available yet. Train a model and save it to "
            "the registry to enable predictions on new inputs."
        )
        if prediction_result is not None and st.button(
            "Save Trained Model to Registry", key="save_trained_model_to_registry"
        ):
            _save_and_select_version(settings, prediction_result)
    else:
        if prediction_result is not None and st.button(
            "Save Trained Model to Registry", key="save_trained_model_to_registry"
        ):
            _save_and_select_version(settings, prediction_result)

        version_key = "prediction_model_version"
        if st.session_state.get(version_key) not in registered_versions:
            st.session_state[version_key] = preferred_registered_version(
                registered_versions, active_version
            )

        selected_version = st.selectbox(
            "Saved model version",
            options=registered_versions,
            key=version_key,
        )
        try:
            bundle = load_registered_bundle(registry, selected_version)
        except Exception as exc:
            bundle = None
            st.error(f"Could not load model version {selected_version}: {exc}")

        if bundle is not None:
            st.caption(
                f"Loaded {bundle.model_name} · {bundle.version} · "
                f"{bundle.metadata.task_type} · target: {bundle.metadata.target_column}"
            )
            numerical_columns = bundle.feature_metadata.numerical_columns
            categorical_columns = bundle.feature_metadata.categorical_columns
            feature_columns = numerical_columns + categorical_columns

            if dataset_columns is not None:
                schema = compare_feature_schema(
                    feature_columns,
                    dataset_columns,
                    target_column=dataset_target_column,
                )
                if not schema.matches:
                    st.warning(
                        f"Feature schema mismatch for saved version {bundle.version}. "
                        "The prediction form uses the loaded model's expected features, "
                        "which differ from the currently uploaded dataset. Train and save "
                        "a new model version on this dataset, then select that version "
                        "to align prediction inputs."
                    )
                    st.caption(
                        f"Model expects: {', '.join(schema.expected_features)}. "
                        f"Current dataset provides: {', '.join(schema.current_features)}."
                    )

            with st.form(f"single_prediction_form_{selected_version}"):
                st.subheader("Single-row prediction")
                input_values = {}
                for feature in numerical_columns:
                    input_values[feature] = st.number_input(
                        feature,
                        value=0.0,
                        key=f"prediction_{selected_version}_{feature}",
                    )
                for feature in categorical_columns:
                    input_values[feature] = st.text_input(
                        feature, key=f"prediction_{selected_version}_{feature}"
                    )
                submit_single = st.form_submit_button("Predict")

            if submit_single:
                try:
                    feature_frame = build_single_feature_frame(
                        bundle.feature_metadata, input_values
                    )
                    output = predict_with_bundle(bundle, feature_frame)
                    st.success(f"Predicted value/class: {output.predictions[0]}")
                    if output.probabilities is not None:
                        st.subheader("Class probabilities")
                        st.dataframe(
                            output.probabilities, width="stretch", hide_index=True
                        )
                except Exception as exc:
                    st.error(f"Prediction failed: {exc}")

            st.subheader("Batch CSV prediction")
            batch_file = st.file_uploader(
                "Upload rows containing the required feature columns",
                type=["csv"],
                key=f"batch_prediction_file_{selected_version}",
            )
            if batch_file is not None:
                try:
                    batch_features = pd.read_csv(batch_file)
                    missing_features = [
                        feature
                        for feature in feature_columns
                        if feature not in batch_features.columns
                    ]
                    if missing_features:
                        st.error(
                            "Batch CSV is missing required feature columns: "
                            + ", ".join(missing_features)
                        )
                    elif st.button(
                        "Predict uploaded rows",
                        key=f"predict_batch_{selected_version}",
                    ):
                        output = predict_with_bundle(bundle, batch_features)
                        predictions = pd.DataFrame({"prediction": output.predictions})
                        if output.probabilities is not None:
                            predictions = pd.concat(
                                [
                                    predictions,
                                    output.probabilities.add_prefix("probability_"),
                                ],
                                axis=1,
                            )
                        st.dataframe(predictions, width="stretch", hide_index=True)
                except Exception as exc:
                    st.error(f"Could not process batch prediction CSV: {exc}")


def _save_and_select_version(settings: Settings, result: PipelineResult) -> None:
    try:
        saved_bundle = save_pipeline_result(ModelRegistry(settings), result)
        st.session_state["prediction_model_version"] = saved_bundle.version
        st.success(f"Saved and selected model version {saved_bundle.version}.")
        st.rerun()
    except Exception as exc:
        st.error(f"Could not save the current model: {exc}")
