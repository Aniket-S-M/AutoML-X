# AutoML Foundation Contracts

## Local app

Install the package and Streamlit UI extra with `pip install -e ".[ui]"`, then
launch the frontend with `streamlit run app/streamlit_app.py` from the project
root. Run the package test suite with `pytest`.

This document records the intended architecture contracts for later milestones.
It does not describe completed ML, API, Airflow, monitoring, Docker, or CI/CD
implementations.

## Data Contract

Data source -> ingestion -> validation -> split -> preprocessing -> model-ready
data -> model training (next milestone).

Ingestion loads configured tabular CSV data and returns a pandas DataFrame. It
does not train models, split data, preprocess features, impute values, or modify
the dataset silently.

Validation checks data quality and schema after ingestion. It reports warnings
for conditions that should be visible downstream, such as duplicate rows or
missing feature values, and raises domain errors for invalid datasets.

Input: a pandas DataFrame.

Target: the configured target column from `Settings.data.target_column`.

Data modules are responsible for loading and validating data. Splitting happens
after validation and before preprocessing is fitted. Target selection must remain
explicit rather than hidden inside model code.

## Preprocessing Contract

Input: validated DataFrame.

Output: transformed train, validation, and test feature matrices, separated
target vectors, fitted preprocessing object, and feature metadata.

Preprocessing separates `X` from `y`, infers numerical and categorical feature
columns from the training split, imputes missing feature values, scales
numerical features, and one-hot encodes categorical features with unknown
categories ignored at transform time. The target is kept separate and is not
scaled or encoded in this milestone.

Data leakage rule: preprocessing transformers are fitted only on the training
split and reused to transform validation, test, and future inference data.

## Training Contract

Input: processed training data.

Output: a trained model and training metadata.

Training metadata should include parameters, random seed, dataset references,
and any relevant fit diagnostics.

## Evaluation Contract

Input: trained model and evaluation data.

Output: metrics dictionary.

Metric names should be stable so model comparison, registry promotion, and
reports can consume them without custom parsing.

## Optimization Contract

Input: training and validation data.

Output: best parameters and optimized model.

Optuna integration should remain behind an optimization boundary so training can
run with or without hyperparameter search.

## Model Artifact Contract

The local registry persists a model bundle with:

- model
- preprocessing pipeline
- feature/schema information
- metrics
- model version and name
- dataset fingerprint and target/task/metric information
- validation and test metrics
- creation timestamp

The bundle and fitted preprocessor are stored with joblib under
`settings.model.artifact_path`; a JSON sidecar stores its metadata. Do not load
joblib files from untrusted sources.

## Registry Contract

Registry versions are append-only identifiers such as `v1`, `v2`, and `v3`.
The registry index is stored at `settings.registry.path/registry.json` and
tracks history and the active version. A typical flow is:

```python
from automl.registry import ModelRegistry

registry = ModelRegistry(settings)
registry.save(pipeline_result)  # Creates the next version and activates it.
bundle = registry.load()        # Loads the active version.
predictions = bundle.predict(new_features)
```

New versions must not overwrite prior versions. Promotion rules can be added in
a later milestone.

## Prediction Contract

Prediction transforms new DataFrames with the saved preprocessor and invokes
the saved estimator. If the target column is present in the input it is dropped;
required feature columns are checked before transformation. HTTP serving remains
outside this implementation.

## Airflow Contract

Airflow will eventually orchestrate reusable ML functions. DAG files should not
contain core data, preprocessing, training, evaluation, optimization, or registry
logic.
