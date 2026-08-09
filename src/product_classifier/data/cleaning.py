"""Conservative text, label, duplicate, and conflict cleaning functions."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Sequence

import numpy as np
import pandas as pd

from product_classifier.config import PREDICTOR_TEXT_COLUMNS, TARGET_COLUMN
from product_classifier.data.text import normalized_product_key_frame
from product_classifier.utils.io import COLUMN_ALIASES, normalized_column_name


def adapt_expected_columns(
    dataframe: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, str], list[str]]:
    """Adapt minor assignment-column variations and document every rename."""

    canonical_names = {*PREDICTOR_TEXT_COLUMNS, TARGET_COLUMN}
    renames: dict[str, str] = {}
    claimed: dict[str, Any] = {}

    for original in dataframe.columns:
        normalized = normalized_column_name(original)
        canonical = (
            normalized if normalized in canonical_names else COLUMN_ALIASES.get(normalized)
        )
        if canonical is None:
            continue
        if canonical in claimed and claimed[canonical] != original:
            raise ValueError(
                f"Columns {claimed[canonical]!r} and {original!r} both map to "
                f"{canonical!r}; automatic adaptation would be ambiguous."
            )
        claimed[canonical] = original
        if original != canonical:
            renames[str(original)] = canonical

    adapted = dataframe.rename(columns=renames).copy()
    if TARGET_COLUMN not in adapted:
        raise KeyError(
            f"Required target column {TARGET_COLUMN!r} was not found. "
            f"Available columns: {adapted.columns.tolist()}"
        )

    predictor_columns = [
        column for column in PREDICTOR_TEXT_COLUMNS if column in adapted.columns
    ]
    if not predictor_columns:
        raise KeyError(
            "None of the expected predictor columns were found: "
            f"{list(PREDICTOR_TEXT_COLUMNS)}"
        )
    return adapted, renames, predictor_columns


def normalize_category(category: pd.Series) -> tuple[pd.Series, dict[str, Any]]:
    """Normalize wholly integer-valued numeric labels to nullable integer IDs."""

    string_values = category.astype("string")
    blank_mask = string_values.fillna("").str.strip().eq("")
    missing_mask = category.isna() | blank_mask
    stripped = string_values.str.strip().mask(missing_mask, pd.NA)
    non_missing = stripped[~missing_mask]
    numeric = pd.to_numeric(non_missing, errors="coerce")
    numeric_array = numeric.to_numpy(dtype=float, na_value=np.nan)

    parse_failures = numeric.isna()
    finite_mask = pd.Series(np.isfinite(numeric_array), index=numeric.index)
    integer_mask = pd.Series(
        np.isclose(numeric_array, np.rint(numeric_array), rtol=0.0, atol=1e-12),
        index=numeric.index,
    ) & finite_mask

    all_numeric = bool(not parse_failures.any() and finite_mask.all())
    all_integer_valued = bool(all_numeric and integer_mask.all())
    within_int64 = False
    if all_integer_valued:
        bounds = np.iinfo(np.int64)
        within_int64 = bool(
            ((numeric_array >= bounds.min) & (numeric_array <= bounds.max)).all()
        )

    normalized_to_integer = bool(all_integer_valued and within_int64)
    if normalized_to_integer:
        normalized = pd.Series(pd.NA, index=category.index, dtype="Int64", name=category.name)
        normalized.loc[non_missing.index] = np.rint(numeric_array).astype(np.int64)
    else:
        normalized = stripped.astype("string").rename(category.name)

    return normalized, {
        "original_dtype": str(category.dtype),
        "normalized_dtype": str(normalized.dtype),
        "original_null_count": int(category.isna().sum()),
        "blank_string_label_count": int((blank_mask & category.notna()).sum()),
        "valid_non_missing_label_count": int(len(non_missing)),
        "all_non_null_labels_are_numeric": all_numeric,
        "all_non_null_labels_are_integer_valued": all_integer_valued,
        "all_integer_labels_fit_int64": within_int64 if all_integer_valued else None,
        "normalized_to_clean_integer_ids": normalized_to_integer,
        "numeric_parse_failure_count": int(parse_failures.sum()),
        "numeric_parse_failure_examples": non_missing.loc[parse_failures].head(10).tolist(),
        "non_integer_numeric_label_count": int(
            ((~integer_mask) & (~parse_failures)).sum()
        ),
        "non_integer_numeric_label_examples": non_missing.loc[
            ~integer_mask & ~parse_failures
        ].head(10).tolist(),
        "normalization_policy": (
            "All valid labels were finite integer-valued numbers, so labels were stored "
            "as nullable integer IDs."
            if normalized_to_integer
            else "Labels were preserved as stripped categorical strings because the full "
            "set was not safely representable as integer IDs."
        ),
    }


def clean_text_fields(
    dataframe: pd.DataFrame, text_columns: Sequence[str]
) -> pd.DataFrame:
    """Fill missing text and normalize whitespace without changing semantics."""

    cleaned = dataframe.copy()
    for column in text_columns:
        cleaned[column] = (
            cleaned[column]
            .astype("string")
            .fillna("")
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
        )
    return cleaned


def category_label(value: Any) -> Any:
    """Convert a category scalar to a stable JSON-friendly value."""

    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (np.floating, float)):
        numeric = float(value)
        if math.isfinite(numeric) and numeric.is_integer():
            return int(numeric)
        return numeric if math.isfinite(numeric) else None
    return str(value)


def category_sort_key(value: Any) -> tuple[int, Any]:
    """Sort numeric category IDs before textual IDs, deterministically."""

    converted = category_label(value)
    if isinstance(converted, int):
        return 0, converted
    if isinstance(converted, float):
        return 1, converted
    return 2, str(converted)


def remove_exact_duplicates(
    dataframe: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Collapse exact rows while retaining multiplicity for conflict voting."""

    comparison_columns = dataframe.columns.tolist()
    redundant = dataframe.duplicated(subset=comparison_columns, keep="first")
    participants = dataframe.duplicated(subset=comparison_columns, keep=False)
    group_ids = dataframe.groupby(
        comparison_columns, sort=False, dropna=False, observed=False
    ).ngroup()
    group_sizes = group_ids.value_counts()
    keep_mask = ~redundant

    deduplicated = dataframe.loc[keep_mask].copy()
    deduplicated["_source_row_count"] = (
        group_ids.loc[keep_mask].map(group_sizes).astype("int64").to_numpy()
    )
    duplicate_group_sizes = group_sizes[group_sizes > 1]
    statistics = {
        "comparison_stage": (
            "after text cleaning, category normalization, and missing-target removal"
        ),
        "comparison_columns": comparison_columns,
        "number_of_exact_duplicate_groups": int(len(duplicate_group_sizes)),
        "number_of_exact_duplicated_rows_found": int(redundant.sum()),
        "number_of_rows_participating_in_exact_duplicate_groups": int(
            participants.sum()
        ),
        "number_of_exact_duplicate_rows_removed": int(redundant.sum()),
        "largest_exact_duplicate_group_size": (
            int(duplicate_group_sizes.max()) if not duplicate_group_sizes.empty else 1
        ),
        "multiplicity_preserved_for_category_conflict_voting": True,
    }
    return deduplicated.reset_index(drop=True), statistics


def add_product_key_columns(
    dataframe: pd.DataFrame, predictor_columns: Sequence[str]
) -> tuple[pd.DataFrame, list[str]]:
    """Add normalized fields used only for product-level identity checks."""

    keyed = dataframe.copy()
    normalized_keys = normalized_product_key_frame(dataframe, predictor_columns)
    key_columns = []
    for index, column in enumerate(predictor_columns):
        key_column = f"__product_key_{index}"
        if key_column in keyed:
            raise ValueError(f"Reserved internal column already exists: {key_column}")
        keyed[key_column] = normalized_keys[column]
        key_columns.append(key_column)
    return keyed, key_columns


def category_vote_counts(group: pd.DataFrame) -> list[tuple[Any, int]]:
    """Sum original record multiplicity per category for a product group."""

    counts = group.groupby(TARGET_COLUMN, sort=False, dropna=False)[
        "_source_row_count"
    ].sum()
    return sorted(
        ((label, int(count)) for label, count in counts.items()),
        key=lambda item: (-item[1], category_sort_key(item[0])),
    )


def resolve_category_conflicts(
    dataframe: pd.DataFrame,
    predictor_columns: Sequence[str],
    sample_size: int = 5,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Resolve strict-majority conflicts and remove ambiguous product groups."""

    keyed, key_columns = add_product_key_columns(dataframe, predictor_columns)
    keyed["__row_order"] = np.arange(len(keyed), dtype=np.int64)
    keyed["__product_group_id"] = keyed.groupby(
        key_columns, sort=False, dropna=False, observed=False
    ).ngroup()
    distinct_counts = keyed.groupby("__product_group_id", sort=False)[
        TARGET_COLUMN
    ].nunique(dropna=True)
    conflict_ids = distinct_counts[distinct_counts > 1].index.tolist()

    source_rows_affected = 0
    rows_after_exact_deduplication = 0
    majority_groups = 0
    ambiguous_groups = 0
    top_ties = 0
    no_majority = 0
    majority_rows_removed = 0
    ambiguous_rows_removed = 0
    ambiguous_source_rows = 0
    representatives: list[pd.Series] = []
    samples: list[dict[str, Any]] = []
    combinations: dict[tuple[Any, ...], dict[str, int]] = defaultdict(
        lambda: {
            "product_group_count": 0,
            "source_rows_affected": 0,
            "rows_after_exact_deduplication": 0,
            "resolved_by_strict_majority": 0,
            "removed_as_ambiguous": 0,
        }
    )

    for group_id in conflict_ids:
        group = keyed.loc[keyed["__product_group_id"].eq(group_id)]
        votes = category_vote_counts(group)
        source_count = int(group["_source_row_count"].sum())
        current_count = int(len(group))
        source_rows_affected += source_count
        rows_after_exact_deduplication += current_count

        category_combination = tuple(
            sorted((category_label(label) for label, _ in votes), key=category_sort_key)
        )
        combination = combinations[category_combination]
        combination["product_group_count"] += 1
        combination["source_rows_affected"] += source_count
        combination["rows_after_exact_deduplication"] += current_count

        max_votes = votes[0][1]
        winners = [label for label, count in votes if count == max_votes]
        has_majority = len(winners) == 1 and max_votes > source_count / 2

        if has_majority:
            majority_groups += 1
            combination["resolved_by_strict_majority"] += 1
            representative = group.iloc[0].copy()
            representative[TARGET_COLUMN] = winners[0]
            representative["_source_row_count"] = source_count
            representatives.append(representative)
            majority_rows_removed += current_count - 1
            action = "kept_one_record_with_strict_majority_category"
            selected_category = category_label(winners[0])
            reason = None
        else:
            ambiguous_groups += 1
            combination["removed_as_ambiguous"] += 1
            ambiguous_rows_removed += current_count
            ambiguous_source_rows += source_count
            selected_category = None
            if len(winners) > 1:
                top_ties += 1
                reason = "tie_for_highest_category_count"
            else:
                no_majority += 1
                reason = "unique_plurality_but_not_more_than_half_of_records"
            action = "removed_ambiguous_product_group"

        if len(samples) < sample_size:
            first = group.iloc[0]
            samples.append(
                {
                    "product_content": {
                        column: first[column] for column in predictor_columns
                    },
                    "normalized_product_content_key": {
                        column: first[key_column]
                        for column, key_column in zip(predictor_columns, key_columns)
                    },
                    "category_vote_counts_using_original_multiplicity": {
                        str(category_label(label)): int(count) for label, count in votes
                    },
                    "source_rows_in_group": source_count,
                    "rows_after_exact_deduplication": current_count,
                    "action": action,
                    "selected_category": selected_category,
                    "ambiguity_reason": reason,
                }
            )

    conflict_mask = keyed["__product_group_id"].isin(conflict_ids)
    non_conflicts = keyed.loc[~conflict_mask].copy()
    if representatives:
        resolved = pd.concat(
            [non_conflicts, pd.DataFrame(representatives)], ignore_index=True
        )
    else:
        resolved = non_conflicts
    resolved = resolved.sort_values("__row_order", kind="stable")
    resolved = resolved.drop(
        columns=[*key_columns, "__row_order", "__product_group_id"]
    ).reset_index(drop=True)

    category_combinations = [
        {"categories": list(categories), **statistics}
        for categories, statistics in sorted(
            combinations.items(), key=lambda item: tuple(map(str, item[0]))
        )
    ]
    return resolved, {
        "product_content_key_columns": list(predictor_columns),
        "key_normalization": [
            "convert to string",
            "strip leading/trailing whitespace",
            "collapse repeated whitespace",
            "lowercase",
        ],
        "category_excluded_from_product_key": True,
        "vote_basis": (
            "original record multiplicities retained before exact-row deduplication"
        ),
        "majority_definition": "one category has more than half of source records",
        "number_of_product_groups_with_category_conflicts": int(len(conflict_ids)),
        "number_resolved_using_strict_majority_voting": int(majority_groups),
        "number_removed_as_ambiguous": int(ambiguous_groups),
        "number_removed_because_of_ties": int(top_ties),
        "number_removed_without_a_strict_majority": int(no_majority),
        "number_of_source_rows_affected": int(source_rows_affected),
        "number_of_rows_affected_after_exact_deduplication": int(
            rows_after_exact_deduplication
        ),
        "rows_removed_from_majority_resolved_groups": int(majority_rows_removed),
        "rows_removed_from_ambiguous_groups": int(ambiguous_rows_removed),
        "source_rows_represented_by_removed_ambiguous_groups": int(
            ambiguous_source_rows
        ),
        "total_rows_removed_during_conflict_resolution": int(
            len(dataframe) - len(resolved)
        ),
        "category_combinations_involved": category_combinations,
        "conflict_examples": samples,
    }


def remove_remaining_product_duplicates(
    dataframe: pd.DataFrame, predictor_columns: Sequence[str]
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Keep one representative for every remaining normalized product key."""

    keyed, key_columns = add_product_key_columns(dataframe, predictor_columns)
    redundant = keyed.duplicated(subset=key_columns, keep="first")
    participants = keyed.duplicated(subset=key_columns, keep=False)
    group_sizes = keyed.groupby(
        key_columns, sort=False, dropna=False, observed=False
    ).size()
    duplicate_sizes = group_sizes[group_sizes > 1]
    cleaned = keyed.loc[~redundant].drop(columns=key_columns).reset_index(drop=True)

    verification = normalized_product_key_frame(cleaned, predictor_columns)
    remaining = int(verification.duplicated(keep=False).sum())
    return cleaned, {
        "number_of_remaining_duplicate_product_groups": int(len(duplicate_sizes)),
        "number_of_rows_participating_in_remaining_duplicate_product_groups": int(
            participants.sum()
        ),
        "number_of_duplicate_product_records_removed": int(redundant.sum()),
        "largest_remaining_duplicate_product_group_size": (
            int(duplicate_sizes.max()) if not duplicate_sizes.empty else 1
        ),
        "remaining_duplicate_product_rows_after_removal": remaining,
        "one_row_per_normalized_product_key_verified": remaining == 0,
    }
