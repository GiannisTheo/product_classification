"""Reusable exploratory and distribution-analysis functions."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from product_classifier.config import BRAND_COLUMN, PREDICTOR_TEXT_COLUMNS, TARGET_COLUMN
from product_classifier.data.cleaning import category_label, category_sort_key


def safe_percentage(numerator: int, denominator: int) -> float:
    """Calculate a percentage without producing NaN or infinity."""

    return float(numerator / denominator * 100.0) if denominator else 0.0


def missing_value_analysis(dataframe: pd.DataFrame) -> dict[str, Any]:
    """Summarize null and empty-string values column by column."""

    row_count = len(dataframe)
    missing_counts = dataframe.isna().sum()
    empty_counts: dict[str, int] = {}
    for column in dataframe.columns:
        if pd.api.types.is_object_dtype(dataframe[column]) or isinstance(
            dataframe[column].dtype, pd.StringDtype
        ):
            values = dataframe[column].astype("string")
            empty_counts[str(column)] = int(
                values.fillna("").str.strip().eq("").sum()
            )

    return {
        "row_count_denominator": int(row_count),
        "missing_count_by_column": {
            str(column): int(count) for column, count in missing_counts.items()
        },
        "missing_percentage_by_column": {
            str(column): safe_percentage(int(count), row_count)
            for column, count in missing_counts.items()
        },
        "empty_or_missing_text_count_by_column": empty_counts,
    }


def analyze_dataset(
    dataframe: pd.DataFrame,
    source_path: Path,
    project_directory: Path,
    original_columns: list[str],
    column_renames: dict[str, str],
    predictor_columns: list[str],
    discovery_metadata: dict[str, Any],
) -> dict[str, Any]:
    """Describe the loaded dataset's structure and cardinalities."""

    return {
        "source_path": str(source_path.relative_to(project_directory)),
        "source_size_bytes": int(source_path.stat().st_size),
        "shape": {"rows": int(dataframe.shape[0]), "columns": int(dataframe.shape[1])},
        "original_column_names": original_columns,
        "analysis_column_names": dataframe.columns.astype(str).tolist(),
        "column_name_adaptations": column_renames,
        "expected_columns_missing": [
            column
            for column in (*PREDICTOR_TEXT_COLUMNS, TARGET_COLUMN)
            if column not in dataframe.columns
        ],
        "target_column": TARGET_COLUMN,
        "predictor_columns_used": predictor_columns,
        "data_types": {
            str(column): str(dtype) for column, dtype in dataframe.dtypes.items()
        },
        "unique_non_null_values_by_column": {
            str(column): int(count)
            for column, count in dataframe.nunique(dropna=True).items()
        },
        "memory_usage_bytes_deep": int(
            dataframe.memory_usage(index=True, deep=True).sum()
        ),
        "dataset_discovery": discovery_metadata,
    }


def numeric_distribution_statistics(values: pd.Series) -> dict[str, Any]:
    """Produce JSON-safe descriptive statistics for numeric values."""

    numeric = pd.to_numeric(values, errors="coerce").dropna().astype(float)
    if numeric.empty:
        return {
            "count": 0,
            "min": None,
            "max": None,
            "mean": None,
            "standard_deviation": None,
            "25th_percentile": None,
            "median": None,
            "75th_percentile": None,
            "95th_percentile": None,
            "99th_percentile": None,
        }

    return {
        "count": int(len(numeric)),
        "min": float(numeric.min()),
        "max": float(numeric.max()),
        "mean": float(numeric.mean()),
        "standard_deviation": (
            float(numeric.std(ddof=1)) if len(numeric) > 1 else 0.0
        ),
        "25th_percentile": float(numeric.quantile(0.25)),
        "median": float(numeric.median()),
        "75th_percentile": float(numeric.quantile(0.75)),
        "95th_percentile": float(numeric.quantile(0.95)),
        "99th_percentile": float(numeric.quantile(0.99)),
    }


def analyze_text(
    dataframe: pd.DataFrame, text_columns: Sequence[str]
) -> dict[str, Any]:
    """Analyze per-field lengths and combined text word counts."""

    per_column: dict[str, Any] = {}
    combined_word_count = pd.Series(0, index=dataframe.index, dtype="int64")
    for column in text_columns:
        raw = dataframe[column]
        values = raw.astype("string").fillna("")
        character_length = values.str.len().astype("int64")
        word_count = values.str.split().str.len().fillna(0).astype("int64")
        combined_word_count = combined_word_count.add(
            word_count, fill_value=0
        ).astype("int64")
        empty = values.str.strip().eq("")
        per_column[column] = {
            "missing_count": int(raw.isna().sum()),
            "empty_or_whitespace_count_including_missing": int(empty.sum()),
            "non_empty_count": int((~empty).sum()),
            "character_length_statistics_all_rows": numeric_distribution_statistics(
                character_length
            ),
            "word_count_statistics_all_rows": numeric_distribution_statistics(word_count),
        }

    return {
        "text_columns_analyzed": list(text_columns),
        "length_statistics_include_empty_text_as_zero": True,
        "per_column": per_column,
        "combined_text_word_count_statistics": numeric_distribution_statistics(
            combined_word_count
        ),
        "combined_text_empty_row_count": int(combined_word_count.eq(0).sum()),
    }


def analyze_categories(category: pd.Series) -> dict[str, Any]:
    """Describe category counts, percentages, and imbalance."""

    non_missing = category.dropna()
    ordered_counts = sorted(
        non_missing.value_counts(dropna=True).items(),
        key=lambda item: (-int(item[1]), category_sort_key(item[0])),
    )
    labeled_rows = int(len(non_missing))
    count_mapping = {
        str(category_label(label)): int(count) for label, count in ordered_counts
    }
    percentage_mapping = {
        str(category_label(label)): safe_percentage(int(count), labeled_rows)
        for label, count in ordered_counts
    }

    if ordered_counts:
        largest_count = int(ordered_counts[0][1])
        smallest_count = int(min(count for _, count in ordered_counts))
        largest_labels = [
            category_label(label)
            for label, count in ordered_counts
            if int(count) == largest_count
        ]
        smallest_labels = [
            category_label(label)
            for label, count in ordered_counts
            if int(count) == smallest_count
        ]
        median_size = float(np.median([int(count) for _, count in ordered_counts]))
        imbalance_ratio = float(largest_count / smallest_count) if smallest_count else None
    else:
        largest_count = smallest_count = 0
        largest_labels = smallest_labels = []
        median_size = None
        imbalance_ratio = None

    return {
        "total_rows": int(len(category)),
        "labeled_rows": labeled_rows,
        "missing_category_count": int(category.isna().sum()),
        "number_of_categories": int(len(ordered_counts)),
        "percentage_denominator": "non-missing/labeled rows",
        "category_counts": count_mapping,
        "category_percentages": percentage_mapping,
        "largest_category": (
            {"category": largest_labels[0], "count": largest_count}
            if largest_labels
            else None
        ),
        "categories_tied_for_largest": largest_labels,
        "smallest_category": (
            {"category": smallest_labels[0], "count": smallest_count}
            if smallest_labels
            else None
        ),
        "categories_tied_for_smallest": smallest_labels,
        "median_category_size": median_size,
        "imbalance_ratio_largest_to_smallest": imbalance_ratio,
    }


def analyze_brand(dataframe: pd.DataFrame) -> dict[str, Any] | None:
    """Summarize complete and top brand distributions when available."""

    if BRAND_COLUMN not in dataframe:
        return None
    raw = dataframe[BRAND_COLUMN]
    values = raw.astype("string")
    non_empty_mask = values.notna() & values.fillna("").str.strip().ne("")
    non_empty = values.loc[non_empty_mask]
    counts = non_empty.value_counts()
    total = int(len(non_empty))
    return {
        "missing_count": int(raw.isna().sum()),
        "empty_or_whitespace_count_including_missing": int((~non_empty_mask).sum()),
        "non_empty_count": total,
        "unique_non_empty_brand_count": int(non_empty.nunique()),
        "top_20_brands": [
            {
                "brand": str(brand),
                "count": int(count),
                "percentage_of_non_empty_brands": safe_percentage(int(count), total),
            }
            for brand, count in counts.head(20).items()
        ],
        "brand_counts_all_non_empty_values": {
            str(brand): int(count) for brand, count in counts.items()
        },
    }


def rare_category_analysis(category: pd.Series) -> dict[str, Any]:
    """List rare categories without removing them."""

    counts = category.value_counts(dropna=True)
    result: dict[str, Any] = {
        "policy": "Rare categories are reported only; none were removed.",
    }
    for threshold in (10, 50, 100):
        ordered = sorted(
            counts[counts < threshold].items(), key=lambda item: category_sort_key(item[0])
        )
        result[f"fewer_than_{threshold}_samples"] = {
            "number_of_categories": int(len(ordered)),
            "categories": [category_label(label) for label, _ in ordered],
            "category_counts": {
                str(category_label(label)): int(count) for label, count in ordered
            },
        }
    return result
