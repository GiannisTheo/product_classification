#!/usr/bin/env python3
"""Run exploratory analysis and conservative cleaning on the raw dataset."""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT_FOR_IMPORTS = Path(__file__).resolve().parents[1]
SRC_DIRECTORY = PROJECT_ROOT_FOR_IMPORTS / "src"
if str(SRC_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SRC_DIRECTORY))

import numpy as np
import pandas as pd

from product_classifier.config import (
    ANALYSIS_REPORT_PATH,
    ARTIFACTS_DIRECTORY,
    CLEANED_DATASET_PATH,
    DATA_ANALYSIS_DIRECTORY,
    GENERATED_DATA_DIRECTORY,
    PROJECT_ROOT,
    REPORTS_DIRECTORY,
    TARGET_COLUMN,
)
from product_classifier.data.analysis import (
    analyze_brand,
    analyze_categories,
    analyze_dataset,
    analyze_text,
    missing_value_analysis,
    rare_category_analysis,
)
from product_classifier.data.cleaning import (
    adapt_expected_columns,
    clean_text_fields,
    normalize_category,
    remove_exact_duplicates,
    remove_remaining_product_duplicates,
    resolve_category_conflicts,
)
from product_classifier.utils.io import (
    identify_dataset,
    load_dataset,
    require_nonempty_file,
    save_json,
)


def print_summary(
    original_rows: int,
    final_rows: int,
    missing_target_rows: int,
    exact_duplicate_rows: int,
    duplicate_product_rows: int,
    conflict_statistics: dict,
    target_after: dict,
) -> None:
    """Print a concise cleaning summary."""

    largest = target_after["largest_category"]
    smallest = target_after["smallest_category"]
    print("Product classification data exploration and cleaning complete")
    print(f"Original dataset size: {original_rows:,} rows")
    print(f"Cleaned dataset size: {final_rows:,} rows")
    print(f"Rows removed for missing targets: {missing_target_rows:,}")
    print(f"Exact duplicate rows removed: {exact_duplicate_rows:,}")
    print(f"Remaining duplicate product records removed: {duplicate_product_rows:,}")
    print(
        "Category conflicts detected: "
        f"{conflict_statistics['number_of_product_groups_with_category_conflicts']:,}"
    )
    print(
        "Conflicts resolved by strict majority: "
        f"{conflict_statistics['number_resolved_using_strict_majority_voting']:,}"
    )
    print(
        "Ambiguous conflict groups removed: "
        f"{conflict_statistics['number_removed_as_ambiguous']:,}"
    )
    print(f"Final categories: {target_after['number_of_categories']:,}")
    if largest and smallest:
        print(f"Largest category: {largest['category']} ({largest['count']:,} rows)")
        print(f"Smallest category: {smallest['category']} ({smallest['count']:,} rows)")
    print(f"Cleaned dataset: {CLEANED_DATASET_PATH}")
    print(f"Analysis report: {ANALYSIS_REPORT_PATH}")


def main() -> None:
    """Discover, analyze, clean, validate, and save the assignment dataset."""

    DATA_ANALYSIS_DIRECTORY.mkdir(parents=True, exist_ok=True)
    source_path, discovery = identify_dataset(
        PROJECT_ROOT,
        excluded_directories=(
            DATA_ANALYSIS_DIRECTORY,
            GENERATED_DATA_DIRECTORY,
            ARTIFACTS_DIRECTORY,
            REPORTS_DIRECTORY,
            PROJECT_ROOT / ".git",
            PROJECT_ROOT / ".venv",
            PROJECT_ROOT / ".pytest_cache",
            PROJECT_ROOT / ".agents",
            PROJECT_ROOT / ".codex",
        ),
    )
    loaded = load_dataset(source_path)
    original_columns = loaded.columns.astype(str).tolist()
    dataframe, renames, predictor_columns = adapt_expected_columns(loaded)

    original_rows = int(len(dataframe))
    dataset_report = analyze_dataset(
        dataframe,
        source_path,
        PROJECT_ROOT,
        original_columns,
        renames,
        predictor_columns,
        discovery,
    )
    missing_before = missing_value_analysis(dataframe)
    text_before = analyze_text(dataframe, predictor_columns)
    brand_before = analyze_brand(dataframe)

    normalized_category, normalization_report = normalize_category(
        dataframe[TARGET_COLUMN]
    )
    target_before = analyze_categories(normalized_category)
    working = clean_text_fields(dataframe, predictor_columns)
    working[TARGET_COLUMN] = normalized_category
    missing_target_mask = working[TARGET_COLUMN].isna()
    missing_target_rows = int(missing_target_mask.sum())
    working = working.loc[~missing_target_mask].reset_index(drop=True)

    exact_deduplicated, exact_statistics = remove_exact_duplicates(working)
    conflict_resolved, conflict_statistics = resolve_category_conflicts(
        exact_deduplicated, predictor_columns
    )
    final_internal, product_statistics = remove_remaining_product_duplicates(
        conflict_resolved, predictor_columns
    )
    final = final_internal.drop(columns=["_source_row_count"])
    final = final[dataframe.columns.tolist()].copy()

    missing_after = missing_value_analysis(final)
    target_after = analyze_categories(final[TARGET_COLUMN])
    text_after = analyze_text(final, predictor_columns)
    brand_after = analyze_brand(final)
    rare_categories = rare_category_analysis(final[TARGET_COLUMN])

    exact_removed = exact_statistics["number_of_exact_duplicate_rows_removed"]
    conflict_removed = conflict_statistics[
        "total_rows_removed_during_conflict_resolution"
    ]
    product_removed = product_statistics[
        "number_of_duplicate_product_records_removed"
    ]
    expected_rows = (
        original_rows
        - missing_target_rows
        - exact_removed
        - conflict_removed
        - product_removed
    )
    reconciliation_passed = int(len(final)) == expected_rows

    report = {
        "report_metadata": {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "script": str(Path(__file__).relative_to(PROJECT_ROOT)),
            "pandas_version": pd.__version__,
            "numpy_version": np.__version__,
        },
        "dataset": dataset_report,
        "missing_values": {
            "before_cleaning": missing_before,
            "after_cleaning": missing_after,
        },
        "target_analysis_before_cleaning": target_before,
        "category_normalization": normalization_report,
        "text_analysis_before_cleaning": text_before,
        "brand_analysis_before_cleaning": brand_before,
        "duplicates": {
            "exact_row_duplicates": exact_statistics,
            "remaining_product_duplicates": product_statistics,
        },
        "category_conflicts": conflict_statistics,
        "cleaning_summary": {
            "original_row_count": original_rows,
            "rows_removed_due_to_missing_or_blank_target": missing_target_rows,
            "exact_duplicate_rows_removed": exact_removed,
            "rows_removed_during_category_conflict_resolution": conflict_removed,
            "rows_removed_from_majority_resolved_conflict_groups": conflict_statistics[
                "rows_removed_from_majority_resolved_groups"
            ],
            "rows_removed_from_ambiguous_conflict_groups": conflict_statistics[
                "rows_removed_from_ambiguous_groups"
            ],
            "remaining_duplicate_product_records_removed": product_removed,
            "total_rows_removed": int(original_rows - len(final)),
            "final_row_count": int(len(final)),
            "expected_final_row_count_from_stage_removals": int(expected_rows),
            "row_count_reconciliation_passed": reconciliation_passed,
            "text_cleaning_policy": {
                "missing_text_replacement": "empty string",
                "leading_and_trailing_whitespace_stripped": True,
                "repeated_whitespace_collapsed": True,
                "lowercased": False,
                "punctuation_removed": False,
            },
            "rare_categories_removed": False,
        },
        "target_analysis_after_cleaning": target_after,
        "text_analysis_after_cleaning": text_after,
        "brand_analysis_after_cleaning": brand_after,
        "rare_categories": rare_categories,
        "cleaned_dataset": {
            "output_path": str(CLEANED_DATASET_PATH.relative_to(PROJECT_ROOT)),
            "shape": {"rows": int(final.shape[0]), "columns": int(final.shape[1])},
            "columns": final.columns.astype(str).tolist(),
            "data_types_before_csv_serialization": {
                str(column): str(dtype) for column, dtype in final.dtypes.items()
            },
        },
    }

    if not reconciliation_passed:
        raise RuntimeError("Cleaning-stage row counts do not reconcile.")
    if not product_statistics["one_row_per_normalized_product_key_verified"]:
        raise RuntimeError("Duplicate product keys remain after cleaning.")

    final.to_csv(CLEANED_DATASET_PATH, index=False)
    save_json(report, ANALYSIS_REPORT_PATH)
    require_nonempty_file(CLEANED_DATASET_PATH)
    require_nonempty_file(ANALYSIS_REPORT_PATH)
    print_summary(
        original_rows,
        len(final),
        missing_target_rows,
        exact_removed,
        product_removed,
        conflict_statistics,
        target_after,
    )


if __name__ == "__main__":
    main()
