"""Streamlit frontend for the reusable AutoML-X workflow."""

import pandas as pd
import streamlit as st

from automl import run_automl
from automl.config.settings import load_settings
from automl.data.profiling import profile_dataset
from automl.data.validation import build_metadata
from automl.engine import RunReport
from automl.exceptions import AllCandidatesFailedError
from automl.session_state import IDENTITY_KEY, RESULT_KEY, invalidate_stale_result
from app.prediction_ui import render_prediction_section


st.set_page_config(page_title="AutoML-X", page_icon="🤖", layout="wide")
base_settings = load_settings()
st.title("🤖 AutoML-X")
st.caption("Automated Machine Learning Platform")
st.header("1. Dataset Explorer")

uploaded_file = st.file_uploader("Upload your dataset", type=["csv"])
if uploaded_file is None:
    invalidate_stale_result(st.session_state, None)
    st.info("Upload a CSV file to begin.")
    render_prediction_section(base_settings)
    st.stop()

try:
    df = pd.read_csv(uploaded_file)
    if df.empty:
        invalidate_stale_result(st.session_state, None)
        st.error("The uploaded dataset is empty.")
        render_prediction_section(base_settings)
        st.stop()
except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
    invalidate_stale_result(st.session_state, None)
    st.error(f"Could not read CSV: {exc}")
    render_prediction_section(base_settings)
    st.stop()

st.success("Dataset uploaded successfully!")
col1, col2, col3 = st.columns(3)
col1.metric("Rows", f"{df.shape[0]:,}")
col2.metric("Columns", df.shape[1])
col3.metric("Missing values", int(df.isna().sum().sum()))
st.subheader("Dataset Preview")
st.dataframe(df.head(10), width="stretch")
st.subheader("Column Information")
st.dataframe(pd.DataFrame({
    "Column": df.columns,
    "Data Type": df.dtypes.astype(str).values,
    "Missing Values": df.isna().sum().values,
    "Unique Values": df.nunique().values,
}), width="stretch")

st.header("2. Experiment Configuration")
col1, col2 = st.columns(2)
with col1:
    target_column = st.selectbox("Target column", options=df.columns.tolist())
    task_type = st.selectbox("Task type", ["classification", "regression"])
with col2:
    metric = st.selectbox("Selection metric", ["accuracy", "precision", "recall", "f1"] if task_type == "classification" else ["mae", "rmse", "r2"])
    random_seed = st.number_input("Random seed", min_value=0, value=42, step=1)

if task_type == "classification":
    target_values = df[target_column].dropna()
    unique_count = int(target_values.nunique())
    unique_ratio = unique_count / max(len(target_values), 1)
    is_float_target = pd.api.types.is_float_dtype(target_values.dtype)
    numeric_target = pd.api.types.is_numeric_dtype(target_values.dtype)
    has_fractional_values = False
    if numeric_target and unique_count:
        numeric_values = pd.to_numeric(target_values, errors="coerce").dropna()
        has_fractional_values = bool(
            ((numeric_values % 1).abs() > 1e-9).any()
        )
    likely_continuous = (
        (numeric_target and has_fractional_values and unique_count >= 5)
        or (is_float_target and unique_count >= 10)
        or (unique_count >= 10 and unique_ratio >= 0.2)
        or unique_count >= 20
    )
    if likely_continuous:
        st.warning(
            f"Classification target `{target_column}` has {unique_count:,} distinct "
            f"values ({unique_ratio:.1%} of non-missing rows). If these values "
            "represent a continuous measurement, switch Task type to `regression`."
        )

current_config = (target_column, task_type, metric, int(random_seed))
active_settings = base_settings.model_copy(
    update={
        "project": base_settings.project.model_copy(update={"random_seed": int(random_seed)}),
        "data": base_settings.data.model_copy(update={"target_column": target_column}),
        "training": base_settings.training.model_copy(
            update={"task_type": task_type, "metric": metric, "random_seed": None}
        ),
    }
)
dataset_fingerprint = build_metadata(df, target_column).fingerprint
current_identity = (dataset_fingerprint, current_config)
invalidated = invalidate_stale_result(st.session_state, current_identity)
if invalidated:
    st.info("Dataset or experiment settings changed. Run AutoML again to refresh results.")

st.write("**Experiment summary**")
st.write(f"Target: `{target_column}`")
st.write(f"Task: `{task_type}`")
st.write(f"Selection metric: `{metric}`")
st.write(f"Random seed: `{random_seed}`")

st.header("3. Data Profiling and EDA")
profile = profile_dataset(df, target_column=target_column, task_type=task_type)
overview_tab, distributions_tab, correlations_tab = st.tabs(
    ["Overview & Alerts", "Distributions", "Correlations & Target"]
)

with overview_tab:
    st.subheader("Column summary")
    summary = pd.DataFrame.from_dict(profile.columns, orient="index").rename_axis("Column")
    st.dataframe(summary, width="stretch")

    if profile.warnings:
        st.subheader("Data quality alerts")
        for warning in profile.warnings:
            st.warning(warning)
    else:
        st.success("No data quality alerts for this dataset.")

    if profile.insights:
        st.subheader("Automated insights")
        for insight in profile.insights:
            st.info(insight)

with distributions_tab:
    available_columns = list(profile.plot_data)
    if available_columns:
        selected_column = st.selectbox(
            "Column to inspect",
            options=available_columns,
            index=0,
            key="eda_distribution_column",
        )
        show_all_distributions = st.checkbox(
            "Show all columns at once",
            value=False,
            key="eda_show_all_distributions",
        )
        columns_to_show = available_columns if show_all_distributions else [selected_column]

        for name in columns_to_show:
            chart = profile.plot_data[name]
            st.markdown(f"#### {name}")
            if chart["kind"] == "histogram":
                edges = chart["bin_edges"]
                counts = chart["counts"]
                midpoints = [
                    (edges[index] + edges[index + 1]) / 2
                    for index in range(len(counts))
                ]
                histogram = pd.DataFrame({"Count": counts}, index=midpoints)
                histogram.index.name = "Bin midpoint"
                st.bar_chart(histogram, x_label="Feature value", y_label="Rows")
                box = chart["box"]
                box_summary = pd.DataFrame(
                    [{key: box[key] for key in ("min", "q1", "median", "q3", "max")}]
                )
                st.caption("Five-number box summary")
                st.dataframe(box_summary, width="stretch", hide_index=True)
            else:
                frequencies = pd.DataFrame(
                    {"Count": chart["counts"]}, index=chart["labels"]
                )
                frequencies.index.name = "Category"
                st.bar_chart(frequencies, x_label="Category", y_label="Rows")
    else:
        st.info("No plottable columns are available.")

with correlations_tab:
    st.subheader("Numerical correlations")
    if profile.correlations:
        st.dataframe(pd.DataFrame(profile.correlations), width="stretch")
    else:
        st.info("Correlation analysis needs at least two numerical columns.")

    st.subheader("Target analysis")
    if profile.target:
        target_info = profile.target
        st.caption(f"Task: {target_info.get('task_type', task_type)}")
        if target_info.get("task_type") == "classification" and target_info.get("distribution"):
            target_distribution = pd.DataFrame(
                {
                    "Count": [item["count"] for item in target_info["distribution"]],
                },
                index=[item["value"] for item in target_info["distribution"]],
            )
            target_distribution.index.name = "Class"
            st.bar_chart(target_distribution, x_label="Class", y_label="Rows")
            st.dataframe(target_distribution, width="stretch")
        elif target_info.get("task_type") == "regression":
            target_summary = {
                key: target_info.get(key)
                for key in ("mean", "std", "min", "median", "max")
            }
            st.dataframe(pd.DataFrame([target_summary]), width="stretch", hide_index=True)
        elif target_info.get("error"):
            st.warning(target_info["error"])

st.header("4. Execute AutoML")
if st.button("🚀 Run AutoML", type="primary", width="stretch"):
    st.session_state.pop(RESULT_KEY, None)
    st.session_state.pop("automl_failure_report", None)
    if df[target_column].isna().any():
        st.error("The selected target contains missing values. Please clean the target column before training.")
    else:
        try:
            with st.spinner("Running validation, preprocessing, model training and evaluation..."):
                result = run_automl(settings=active_settings, data_frame=df.copy())
            st.session_state[RESULT_KEY] = result
            st.session_state[IDENTITY_KEY] = current_identity
            st.session_state["automl_failure_identity"] = None
            st.success("AutoML execution completed successfully!")
        except AllCandidatesFailedError as exc:
            report = RunReport.all_candidates_failed(dataset_fingerprint, [], exc.failed_models)
            st.session_state["automl_failure_report"] = report.as_dict()
            st.session_state["automl_failure_identity"] = current_identity
            st.session_state[IDENTITY_KEY] = current_identity
            st.error("All model candidates failed.")
            for candidate in report.candidates:
                st.warning(f"{candidate.name} — failed: {candidate.error}")
        except Exception as exc:
            st.error(f"AutoML execution failed: {exc}")

result = st.session_state.get(RESULT_KEY)
if result is not None and st.session_state.get(IDENTITY_KEY) == current_identity:
    st.header("5. Experiment Results")
    st.subheader("Data Validation")
    metadata = result.validation.metadata
    col1, col2, col3 = st.columns(3)
    col1.metric("Validated rows", metadata.row_count)
    col2.metric("Original columns", metadata.column_count)
    col3.metric("Validation warnings", len(result.validation.warnings))
    for warning in result.validation.warnings:
        st.warning(warning)

    st.subheader("Candidate Status and Validation Metrics")
    st.dataframe(pd.DataFrame(result.report.as_dict()["candidates"]), width="stretch", hide_index=True)
    st.subheader("Selected Model")
    st.success(f"Best model: {result.training.best_model_name}")
    st.subheader("Final Test Metrics")
    test_metrics = result.training.test_metrics.as_dict()
    metric_columns = st.columns(len(test_metrics))
    for column, (name, value) in zip(metric_columns, test_metrics.items()):
        column.metric(name.upper(), f"{value:.4f}")
elif st.session_state.get("automl_failure_identity") == current_identity:
    st.header("5. Experiment Results")
    st.subheader("Candidate Status")
    st.error("All model candidates failed.")
    failures = st.session_state.get("automl_failure_report", {}).get("candidates", [])
    if failures:
        st.dataframe(pd.DataFrame(failures), width="stretch", hide_index=True)

prediction_result = st.session_state.get(RESULT_KEY)
if st.session_state.get(IDENTITY_KEY) != current_identity:
    prediction_result = None
render_prediction_section(
    active_settings,
    prediction_result,
    dataset_columns=[str(column) for column in df.columns],
    dataset_target_column=str(target_column),
)
