"""Streamlit-free tabular profiling and plot-ready summaries."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype


@dataclass(frozen=True)
class DataProfile:
    """JSON-friendly dataset summaries, warnings, insights, and chart data."""

    row_count: int
    column_count: int
    columns: dict[str, dict[str, Any]]
    correlations: dict[str, dict[str, float | None]]
    target: dict[str, Any] | None
    warnings: list[str]
    insights: list[str]
    plot_data: dict[str, dict[str, Any]]

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def profile_dataset(
    data_frame: pd.DataFrame,
    target_column: str | None = None,
    task_type: str | None = None,
    *,
    max_categories: int = 20,
    histogram_bins: int = 20,
) -> DataProfile:
    """Summarize a DataFrame without changing it or importing UI libraries."""
    if data_frame.empty or not len(data_frame.columns):
        raise ValueError("Cannot profile an empty DataFrame")
    if target_column is not None and target_column not in data_frame.columns:
        raise ValueError(f"Target column is missing: {target_column}")

    columns: dict[str, dict[str, Any]] = {}
    plot_data: dict[str, dict[str, Any]] = {}
    warnings: list[str] = []
    insights: list[str] = []
    numeric_names: list[str] = []
    duplicate_count = int(data_frame.duplicated().sum())
    if duplicate_count:
        warnings.append(f"Dataset contains {duplicate_count} duplicate rows")

    for name in data_frame.columns:
        series = data_frame[name]
        key = str(name)
        missing = int(series.isna().sum())
        info: dict[str, Any] = {
            "dtype": str(series.dtype),
            "missing_count": missing,
            "missing_fraction": float(missing / len(series)),
            "unique_count": int(series.nunique(dropna=True)),
            "constant": bool(series.nunique(dropna=True) <= 1),
        }
        if missing:
            warnings.append(f"{key} has {missing} missing values ({missing / len(series):.1%})")
        if info["constant"]:
            insights.append(f"{key} is constant or has no non-missing values")

        if is_numeric_dtype(series):
            numeric_names.append(key)
            numeric = series.dropna().astype(float)
            quantiles = numeric.quantile([0.25, 0.5, 0.75]) if not numeric.empty else pd.Series(dtype=float)
            q1, median, q3 = (float(quantiles.loc[q]) for q in (0.25, 0.5, 0.75)) if len(quantiles) else (None, None, None)
            iqr = (q3 - q1) if q1 is not None else None
            outlier_count = int(((numeric < q1 - 1.5 * iqr) | (numeric > q3 + 1.5 * iqr)).sum()) if iqr is not None else 0
            zero_fraction = float((numeric == 0).mean()) if not numeric.empty else 0.0
            skewness = float(numeric.skew()) if len(numeric) > 2 and pd.notna(numeric.skew()) else 0.0
            info.update({
                "mean": float(numeric.mean()) if not numeric.empty else None,
                "std": float(numeric.std()) if len(numeric) > 1 else None,
                "min": float(numeric.min()) if not numeric.empty else None,
                "q1": q1,
                "median": median,
                "q3": q3,
                "max": float(numeric.max()) if not numeric.empty else None,
                "outlier_count_iqr": outlier_count,
                "zero_fraction": zero_fraction,
                "skewness": skewness,
            })
            if outlier_count:
                warnings.append(f"{key} has {outlier_count} IQR-rule outlier values")
            if zero_fraction >= 0.5:
                warnings.append(f"{key} is zero-heavy ({zero_fraction:.1%} of non-missing values are zero)")
                insights.append(f"{key} is dominated by zero values; confirm that zero represents a valid measurement")
            if abs(skewness) >= 1:
                insights.append(f"{key} has a strongly skewed distribution (skewness {skewness:.2f})")
            counts, edges = np.histogram(numeric, bins=min(histogram_bins, max(1, numeric.nunique()))) if not numeric.empty else (np.array([]), np.array([]))
            plot_data[key] = {
                "kind": "histogram",
                "counts": counts.astype(int).tolist(),
                "bin_edges": edges.astype(float).tolist(),
                "box": {"min": info["min"], "q1": q1, "median": median, "q3": q3, "max": info["max"]},
            }
        else:
            counts = series.astype("string").fillna("<missing>").value_counts().head(max_categories)
            info["top_values"] = [{"value": str(value), "count": int(count)} for value, count in counts.items()]
            if len(series.dropna()) and len(counts) and counts.iloc[0] / len(series.dropna()) >= 0.9:
                insights.append(f"{key} is dominated by category {counts.index[0]!s}")
            plot_data[key] = {"kind": "categorical", "labels": [str(v) for v in counts.index], "counts": [int(v) for v in counts.values]}
        columns[key] = info

    correlations: dict[str, dict[str, float | None]] = {}
    if len(numeric_names) > 1:
        corr = data_frame[numeric_names].corr()
        correlations = {
            str(row): {str(col): (float(value) if pd.notna(value) else None) for col, value in values.items()}
            for row, values in corr.to_dict(orient="index").items()
        }
        for index, left in enumerate(numeric_names):
            for right in numeric_names[index + 1:]:
                value = correlations[left][right]
                if value is not None and abs(value) >= 0.9:
                    insights.append(f"{left} and {right} have a strong numeric correlation ({value:.2f})")

    target: dict[str, Any] | None = None
    if target_column is not None:
        target_series = data_frame[target_column]
        task = task_type or ("regression" if is_numeric_dtype(target_series) else "classification")
        if task == "classification":
            counts = target_series.astype("string").fillna("<missing>").value_counts()
            fractions = target_series.value_counts(normalize=True, dropna=True)
            target = {"task_type": task, "class_count": int(target_series.nunique(dropna=True)), "distribution": [{"value": str(v), "count": int(c)} for v, c in counts.items()]}
            if len(fractions) and fractions.iloc[0] >= 0.9:
                warnings.append("Classification target is highly imbalanced (largest class is at least 90%)")
                insights.append(f"Class {fractions.index[0]!s} dominates the target ({fractions.iloc[0]:.1%})")
        elif task == "regression" and is_numeric_dtype(target_series):
            numeric = target_series.dropna().astype(float)
            target = {"task_type": task, "mean": float(numeric.mean()) if len(numeric) else None, "std": float(numeric.std()) if len(numeric) > 1 else None, "min": float(numeric.min()) if len(numeric) else None, "median": float(numeric.median()) if len(numeric) else None, "max": float(numeric.max()) if len(numeric) else None}
            hist = plot_data.get(str(target_column))
            if hist:
                target["histogram"] = hist
        else:
            target = {"task_type": task, "error": "Regression target is not numeric"}
        insights.append(f"Target profiling completed for {task}")

    if duplicate_count:
        insights.append(f"{duplicate_count} duplicate rows may affect evaluation")
    return DataProfile(len(data_frame), len(data_frame.columns), columns, correlations, target, warnings, insights, plot_data)
