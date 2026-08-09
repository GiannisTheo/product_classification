"""Validation, label encoding, deterministic splitting, and leakage checks."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from product_classifier.config import (
    LABEL_COLUMN,
    MODEL_TEXT_COLUMN,
    PREDICTOR_TEXT_COLUMNS,
    RANDOM_SEED,
    TARGET_COLUMN,
    TEST_SIZE,
    TRAIN_SIZE,
    VALIDATION_SIZE,
)
from product_classifier.data.analysis import safe_percentage
from product_classifier.data.cleaning import category_label, category_sort_key
from product_classifier.data.text import normalized_product_key_frame


SPLIT_NAMES = ("train", "validation", "test")


def validate_cleaned_dataset(
    dataframe: pd.DataFrame,
    analysis_report: Mapping[str, Any],
    predictor_columns: Sequence[str] = PREDICTOR_TEXT_COLUMNS,
    target_column: str = TARGET_COLUMN,
) -> dict[str, Any]:
    """Validate stage-one invariants before any model-data transformation."""

    required_columns = [*predictor_columns, target_column]
    missing_columns = [column for column in required_columns if column not in dataframe]
    if missing_columns:
        raise ValueError(f"Cleaned dataset is missing required columns: {missing_columns}")

    missing_targets = int(dataframe[target_column].isna().sum())
    if missing_targets:
        raise ValueError(
            f"Cleaned dataset contains {missing_targets} missing target values. "
            "Rerun the data-analysis cleaning stage."
        )

    if not pd.api.types.is_integer_dtype(dataframe[target_column].dtype):
        raise ValueError(
            f"{target_column!r} must contain normalized integer category IDs; "
            f"found dtype {dataframe[target_column].dtype}."
        )

    exact_duplicates = int(dataframe.duplicated().sum())
    if exact_duplicates:
        raise ValueError(
            f"Cleaned dataset contains {exact_duplicates} duplicate rows. "
            "Rerun the data-analysis cleaning stage."
        )

    keys = normalized_product_key_frame(dataframe, predictor_columns)
    duplicate_product_rows = int(keys.duplicated(keep=False).sum())
    if duplicate_product_rows:
        raise ValueError(
            "Cleaned dataset contains "
            f"{duplicate_product_rows} rows with repeated normalized product keys."
        )

    text_values = dataframe[list(predictor_columns)].astype("string").fillna("")
    empty_product_content = int(
        text_values.apply(lambda column: column.str.strip().eq(""))
        .all(axis=1)
        .sum()
    )
    if empty_product_content:
        raise ValueError(
            f"Found {empty_product_content} products with no usable predictor text."
        )

    actual_counts = {
        str(category_label(label)): int(count)
        for label, count in dataframe[target_column].value_counts().items()
    }
    actual_category_count = int(dataframe[target_column].nunique())
    try:
        expected_category_count = int(
            analysis_report["target_analysis_after_cleaning"]["number_of_categories"]
        )
        expected_counts = {
            str(key): int(value)
            for key, value in analysis_report["target_analysis_after_cleaning"][
                "category_counts"
            ].items()
        }
        expected_row_count = int(analysis_report["cleaned_dataset"]["shape"]["rows"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            "analysis.json does not contain the expected cleaned-dataset invariants."
        ) from error

    if actual_category_count != expected_category_count:
        raise ValueError(
            "Category-count mismatch between cleaned_dataset.csv and analysis.json: "
            f"{actual_category_count} versus {expected_category_count}."
        )
    if actual_counts != expected_counts:
        raise ValueError(
            "Per-category counts in cleaned_dataset.csv do not match analysis.json."
        )
    if len(dataframe) != expected_row_count:
        raise ValueError(
            "Row-count mismatch between cleaned_dataset.csv and analysis.json: "
            f"{len(dataframe)} versus {expected_row_count}."
        )

    return {
        "required_columns_present": True,
        "missing_target_rows": missing_targets,
        "category_dtype": str(dataframe[target_column].dtype),
        "integer_category_ids_verified": True,
        "exact_duplicate_rows": exact_duplicates,
        "duplicate_normalized_product_key_rows": duplicate_product_rows,
        "empty_product_content_rows": empty_product_content,
        "analysis_report_row_count_match": True,
        "analysis_report_category_count_match": True,
        "analysis_report_category_distribution_match": True,
        "passed": True,
    }


def validate_model_text(
    dataframe: pd.DataFrame, model_text_column: str = MODEL_TEXT_COLUMN
) -> dict[str, Any]:
    """Verify the constructed model representation is present and non-empty."""

    if model_text_column not in dataframe:
        raise ValueError(f"Prepared dataset is missing {model_text_column!r}.")
    values = dataframe[model_text_column].astype("string")
    missing = int(values.isna().sum())
    empty = int(values.fillna("").str.strip().eq("").sum())
    if missing or empty:
        raise ValueError(
            f"{model_text_column!r} contains {missing} missing and {empty} empty rows."
        )
    return {
        "missing_model_text_rows": missing,
        "empty_model_text_rows": empty,
        "unique_model_text_values": int(values.nunique()),
        "passed": True,
    }


def create_label_mapping(
    category: pd.Series,
) -> tuple[dict[int, int], dict[int, int]]:
    """Create deterministic original-category ↔ consecutive-label mappings."""

    if category.isna().any() or not pd.api.types.is_integer_dtype(category.dtype):
        raise ValueError("Label mapping requires non-missing integer category IDs.")
    categories = sorted(int(value) for value in category.unique())
    category_to_label = {category_id: label for label, category_id in enumerate(categories)}
    label_to_category = {label: category_id for category_id, label in category_to_label.items()}
    return category_to_label, label_to_category


def add_internal_labels(
    dataframe: pd.DataFrame,
    category_to_label: Mapping[int, int],
    target_column: str = TARGET_COLUMN,
    label_column: str = LABEL_COLUMN,
) -> pd.DataFrame:
    """Add consecutive internal labels while retaining original category IDs."""

    prepared = dataframe.copy()
    prepared[label_column] = prepared[target_column].map(category_to_label)
    if prepared[label_column].isna().any():
        unknown = prepared.loc[prepared[label_column].isna(), target_column].unique().tolist()
        raise ValueError(f"Category-to-label mapping is incomplete for categories: {unknown}")
    prepared[label_column] = prepared[label_column].astype("int64")
    return prepared


def serialize_label_mapping(
    category_to_label: Mapping[int, int], label_to_category: Mapping[int, int]
) -> dict[str, Any]:
    """Represent both directions of a label mapping in JSON-safe form."""

    return {
        "number_of_labels": int(len(category_to_label)),
        "mapping_policy": "Original integer category IDs sorted ascending, then enumerated from 0.",
        "category_to_label": {
            str(category_id): int(label)
            for category_id, label in category_to_label.items()
        },
        "label_to_category": {
            str(label): int(category_id)
            for label, category_id in label_to_category.items()
        },
    }


def minimum_count_for_standard_three_way_stratification(
    validation_fraction: float = VALIDATION_SIZE,
    test_fraction: float = TEST_SIZE,
) -> int:
    """Minimum class size whose target quota reaches one in both smaller splits."""

    smallest_evaluation_fraction = min(validation_fraction, test_fraction)
    if smallest_evaluation_fraction <= 0:
        raise ValueError("Validation and test fractions must be positive.")
    return max(3, int(math.ceil(1.0 / smallest_evaluation_fraction)))


def identify_rare_categories_for_splitting(
    category: pd.Series,
    minimum_count: int,
) -> dict[str, Any]:
    """Report categories assigned to training because three-way quotas are unsafe."""

    counts = category.value_counts()
    ordered = sorted(counts.items(), key=lambda item: category_sort_key(item[0]))
    rare = [(label, int(count)) for label, count in ordered if int(count) < minimum_count]
    impossible = [(label, count) for label, count in rare if count < 3]
    return {
        "standard_three_way_stratification_minimum_count": int(minimum_count),
        "minimum_count_rationale": (
            "ceil(1 / min(validation_fraction, test_fraction)); below this count, "
            "a category's nominal quota does not reach one in both evaluation splits"
        ),
        "number_of_categories_requiring_special_handling": int(len(rare)),
        "categories_requiring_special_handling": [
            {
                "category": category_label(label),
                "count": count,
                "handling": "all samples retained in training",
            }
            for label, count in rare
        ],
        "number_of_categories_mathematically_unable_to_appear_in_all_three_splits": int(
            len(impossible)
        ),
        "categories_mathematically_unable_to_appear_in_all_three_splits": [
            {"category": category_label(label), "count": count}
            for label, count in impossible
        ],
        "samples_dropped": 0,
    }


def _apportion_category_rows(
    row_count: int,
    fractions: Sequence[float],
    category_position: int,
) -> tuple[int, int, int]:
    """Allocate one category by largest remainder with deterministic tie balancing."""

    quotas = np.asarray(fractions, dtype=float) * row_count
    allocations = np.floor(quotas).astype(int)
    remaining = int(row_count - allocations.sum())
    fractional_parts = quotas - allocations

    evaluation_priority = (
        (1, 2) if category_position % 2 == 0 else (2, 1)
    )
    tie_order = (0, *evaluation_priority)
    tie_rank = {split_index: rank for rank, split_index in enumerate(tie_order)}
    ranked_splits = sorted(
        range(3),
        key=lambda split_index: (
            -float(fractional_parts[split_index]),
            tie_rank[split_index],
        ),
    )
    for split_index in ranked_splits[:remaining]:
        allocations[split_index] += 1
    return tuple(int(value) for value in allocations)


def stratified_train_validation_test_split(
    dataframe: pd.DataFrame,
    target_column: str = TARGET_COLUMN,
    train_fraction: float = TRAIN_SIZE,
    validation_fraction: float = VALIDATION_SIZE,
    test_fraction: float = TEST_SIZE,
    random_seed: int = RANDOM_SEED,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any], list[dict[str, Any]]]:
    """Create deterministic per-category splits without dropping rare samples."""

    fractions = (train_fraction, validation_fraction, test_fraction)
    if any(fraction <= 0 for fraction in fractions):
        raise ValueError("All split fractions must be positive.")
    if abs(sum(fractions) - 1.0) > 1e-12:
        raise ValueError("Split fractions must sum to 1.0.")
    if dataframe[target_column].isna().any():
        raise ValueError("Cannot stratify rows with missing targets.")

    working = dataframe.reset_index(drop=True)
    minimum_count = minimum_count_for_standard_three_way_stratification(
        validation_fraction, test_fraction
    )
    rare_report = identify_rare_categories_for_splitting(
        working[target_column], minimum_count
    )
    rare_categories = {
        item["category"] for item in rare_report["categories_requiring_special_handling"]
    }

    rng = np.random.default_rng(random_seed)
    split_indices: dict[str, list[int]] = {name: [] for name in SPLIT_NAMES}
    allocations_report: list[dict[str, Any]] = []
    categories = sorted(working[target_column].unique(), key=category_sort_key)

    for category_position, category in enumerate(categories):
        indices = working.index[working[target_column].eq(category)].to_numpy(dtype=int)
        shuffled = rng.permutation(indices)
        normalized_category = category_label(category)
        if normalized_category in rare_categories:
            allocations = (len(shuffled), 0, 0)
            handling = "training_only_special_handling"
        else:
            allocations = _apportion_category_rows(
                len(shuffled), fractions, category_position
            )
            if any(count == 0 for count in allocations):
                raise RuntimeError(
                    f"Category {normalized_category} received an empty standard split: "
                    f"{allocations}."
                )
            handling = "standard_deterministic_stratification"

        train_end = allocations[0]
        validation_end = train_end + allocations[1]
        split_indices["train"].extend(shuffled[:train_end].tolist())
        split_indices["validation"].extend(
            shuffled[train_end:validation_end].tolist()
        )
        split_indices["test"].extend(shuffled[validation_end:].tolist())
        allocations_report.append(
            {
                "category": normalized_category,
                "total": int(len(shuffled)),
                "train": allocations[0],
                "validation": allocations[1],
                "test": allocations[2],
                "handling": handling,
            }
        )

    all_assigned = [index for name in SPLIT_NAMES for index in split_indices[name]]
    if len(all_assigned) != len(working) or len(set(all_assigned)) != len(working):
        raise RuntimeError("Split assignment did not preserve each input row exactly once.")

    splits: dict[str, pd.DataFrame] = {}
    for offset, name in enumerate(SPLIT_NAMES, start=1):
        indices = np.asarray(split_indices[name], dtype=int)
        split_rng = np.random.default_rng(random_seed + offset)
        shuffled_indices = split_rng.permutation(indices)
        splits[name] = working.loc[shuffled_indices].reset_index(drop=True)

    return splits, rare_report, allocations_report


def split_distribution_report(
    split: pd.DataFrame,
    full_dataset: pd.DataFrame,
    target_column: str = TARGET_COLUMN,
) -> dict[str, Any]:
    """Summarize a split and quantify distribution drift from the full dataset."""

    categories = sorted(full_dataset[target_column].unique(), key=category_sort_key)
    full_counts = full_dataset[target_column].value_counts().reindex(categories, fill_value=0)
    split_counts = split[target_column].value_counts().reindex(categories, fill_value=0)
    full_percentages = full_counts / len(full_dataset) * 100.0
    split_percentages = (
        split_counts / len(split) * 100.0
        if len(split)
        else pd.Series(0.0, index=categories)
    )
    deviations = split_percentages - full_percentages
    absolute_deviations = deviations.abs()

    return {
        "number_of_rows": int(len(split)),
        "percentage_of_complete_dataset": safe_percentage(len(split), len(full_dataset)),
        "number_of_categories": int(split[target_column].nunique()),
        "category_counts": {
            str(category_label(label)): int(split_counts.loc[label])
            for label in categories
        },
        "category_percentages": {
            str(category_label(label)): float(split_percentages.loc[label])
            for label in categories
        },
        "distribution_comparison_to_full_dataset": {
            "metric_unit": "percentage points",
            "mean_absolute_category_percentage_point_deviation": float(
                absolute_deviations.mean()
            ),
            "maximum_absolute_category_percentage_point_deviation": float(
                absolute_deviations.max()
            ),
            "total_variation_distance_percentage_points": float(
                absolute_deviations.sum() / 2.0
            ),
            "category_percentage_point_deviations": {
                str(category_label(label)): float(deviations.loc[label])
                for label in categories
            },
        },
    }


def _normalized_product_key_set(
    dataframe: pd.DataFrame, predictor_columns: Sequence[str]
) -> set[tuple[Any, ...]]:
    keys = normalized_product_key_frame(dataframe, predictor_columns)
    return set(keys.itertuples(index=False, name=None))


def assert_no_split_leakage(
    splits: Mapping[str, pd.DataFrame],
    predictor_columns: Sequence[str] = PREDICTOR_TEXT_COLUMNS,
    model_text_column: str = MODEL_TEXT_COLUMN,
) -> dict[str, Any]:
    """Assert product keys and exact model text do not cross split boundaries."""

    missing_splits = [name for name in SPLIT_NAMES if name not in splits]
    if missing_splits:
        raise ValueError(f"Missing required splits for leakage checks: {missing_splits}")

    product_keys = {
        name: _normalized_product_key_set(splits[name], predictor_columns)
        for name in SPLIT_NAMES
    }
    model_text_values = {
        name: set(splits[name][model_text_column].astype(str)) for name in SPLIT_NAMES
    }
    pair_names = (
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    )
    checks: dict[str, Any] = {}
    failures = []
    for left, right in pair_names:
        key_overlap = product_keys[left].intersection(product_keys[right])
        text_overlap = model_text_values[left].intersection(model_text_values[right])
        passed = not key_overlap and not text_overlap
        check_name = f"{left}_vs_{right}"
        checks[check_name] = {
            "normalized_product_key_overlap_count": int(len(key_overlap)),
            "exact_model_text_overlap_count": int(len(text_overlap)),
            "passed": passed,
        }
        if not passed:
            failures.append(
                f"{left}↔{right}: {len(key_overlap)} product-key and "
                f"{len(text_overlap)} model-text overlaps"
            )

    if failures:
        raise AssertionError("Data leakage detected: " + "; ".join(failures))
    return {
        "product_content_key_columns": list(predictor_columns),
        "product_key_normalization": (
            "string conversion, strip, whitespace collapse, lowercase; category excluded"
        ),
        "pairwise_checks": checks,
        "all_checks_passed": True,
    }
