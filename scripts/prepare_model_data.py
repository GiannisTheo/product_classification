#!/usr/bin/env python3
"""Prepare field-marked model text, labels, and leakage-safe dataset splits."""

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
    CLEANED_DATASET_PATH,
    LABEL_COLUMN,
    LABEL_MAPPING_PATH,
    MODELING_DATASET_PATH,
    MODEL_TEXT_COLUMN,
    MODEL_TEXT_FIELDS,
    PREPARATION_REPORT_PATH,
    PROCESSED_DATA_DIRECTORY,
    PROJECT_ROOT,
    RANDOM_SEED,
    SPLITS_DIRECTORY,
    TARGET_COLUMN,
    TEST_SIZE,
    TEST_SPLIT_PATH,
    TRAIN_SIZE,
    TRAIN_SPLIT_PATH,
    VALIDATION_SIZE,
    VALIDATION_SPLIT_PATH,
)
from product_classifier.data.analysis import numeric_distribution_statistics
from product_classifier.data.splitting import (
    add_internal_labels,
    assert_no_split_leakage,
    create_label_mapping,
    serialize_label_mapping,
    split_distribution_report,
    stratified_train_validation_test_split,
    validate_cleaned_dataset,
    validate_model_text,
)
from product_classifier.data.text import add_model_text
from product_classifier.utils.io import (
    load_dataset,
    load_json,
    require_nonempty_file,
    save_json,
)


OUTPUT_PATHS = {
    "modeling_dataset": MODELING_DATASET_PATH,
    "label_mapping": LABEL_MAPPING_PATH,
    "preparation_report": PREPARATION_REPORT_PATH,
    "train": TRAIN_SPLIT_PATH,
    "validation": VALIDATION_SPLIT_PATH,
    "test": TEST_SPLIT_PATH,
}


def print_summary(
    total_rows: int,
    number_of_categories: int,
    splits: dict[str, pd.DataFrame],
    rare_category_count: int,
) -> None:
    """Print a concise model-data preparation summary."""

    print("Prepared modeling dataset")
    print("--------------------------")
    print(f"Total products: {total_rows:,}")
    print(f"Categories: {number_of_categories:,}")
    print()
    print(f"Train:       {len(splits['train']):,}")
    print(f"Validation:  {len(splits['validation']):,}")
    print(f"Test:        {len(splits['test']):,}")
    print()
    print(f"Rare categories requiring special handling: {rare_category_count:,}")
    print()
    print("Leakage checks:")
    print("Train ↔ Validation: OK")
    print("Train ↔ Test: OK")
    print("Validation ↔ Test: OK")
    print()
    print("Saved:")
    for path in OUTPUT_PATHS.values():
        print(path.relative_to(PROJECT_ROOT))


def main() -> None:
    """Validate cleaned data, prepare text/labels, split, audit, and save outputs."""

    if not CLEANED_DATASET_PATH.is_file() or not ANALYSIS_REPORT_PATH.is_file():
        raise FileNotFoundError(
            "Stage-one artifacts are missing. Run: python scripts/run_data_analysis.py"
        )

    cleaned = load_dataset(CLEANED_DATASET_PATH, preserve_empty_strings=True)
    analysis_report = load_json(ANALYSIS_REPORT_PATH)
    source_validation = validate_cleaned_dataset(cleaned, analysis_report)

    prepared = add_model_text(cleaned)
    model_text_validation = validate_model_text(prepared)
    category_to_label, label_to_category = create_label_mapping(
        prepared[TARGET_COLUMN]
    )
    prepared = add_internal_labels(prepared, category_to_label)

    source_columns = [column for column in cleaned.columns if column != TARGET_COLUMN]
    prepared = prepared[
        [*source_columns, TARGET_COLUMN, LABEL_COLUMN, MODEL_TEXT_COLUMN]
    ]
    splits, rare_categories, category_allocations = (
        stratified_train_validation_test_split(prepared)
    )
    leakage_checks = assert_no_split_leakage(splits)

    split_reports = {
        name: split_distribution_report(split, prepared)
        for name, split in splits.items()
    }
    model_text_word_count = (
        prepared[MODEL_TEXT_COLUMN].astype("string").str.split().str.len().astype("int64")
    )
    mapping_document = serialize_label_mapping(category_to_label, label_to_category)
    category_counts = {
        str(int(category)): int(count)
        for category, count in prepared[TARGET_COLUMN].value_counts().items()
    }

    report = {
        "report_metadata": {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "script": str(Path(__file__).relative_to(PROJECT_ROOT)),
            "pandas_version": pd.__version__,
            "numpy_version": np.__version__,
        },
        "dataset": {
            "source": str(CLEANED_DATASET_PATH.relative_to(PROJECT_ROOT)),
            "total_rows": int(len(prepared)),
            "number_of_categories": int(prepared[TARGET_COLUMN].nunique()),
            "columns": prepared.columns.tolist(),
            "category_counts": category_counts,
            "source_validation": source_validation,
        },
        "text_preparation": {
            "model_text_column": MODEL_TEXT_COLUMN,
            "text_fields_used": [column for column, _ in MODEL_TEXT_FIELDS],
            "field_markers": {
                column: marker for column, marker in MODEL_TEXT_FIELDS
            },
            "preprocessing": (
                "Missing-safe field concatenation only; case and punctuation preserved; "
                "no stemming, lemmatization, stop-word removal, or TF-IDF processing."
            ),
            **model_text_validation,
            "model_text_word_count": numeric_distribution_statistics(
                model_text_word_count
            ),
        },
        "label_mapping": {
            "number_of_labels": int(len(category_to_label)),
            "path": str(LABEL_MAPPING_PATH.relative_to(PROJECT_ROOT)),
            "mapping_policy": mapping_document["mapping_policy"],
        },
        "split_configuration": {
            "random_seed": RANDOM_SEED,
            "train_fraction": TRAIN_SIZE,
            "validation_fraction": VALIDATION_SIZE,
            "test_fraction": TEST_SIZE,
            "algorithm": (
                "Deterministic per-category shuffle and largest-remainder allocation; "
                "evaluation-split remainder ties alternate by sorted category position."
            ),
            "rare_category_policy": (
                "Categories below the safe three-way threshold remain entirely in train."
            ),
            "category_allocations": category_allocations,
        },
        "splits": split_reports,
        "rare_categories": rare_categories,
        "leakage_checks": leakage_checks,
        "outputs": {
            name: str(path.relative_to(PROJECT_ROOT))
            for name, path in OUTPUT_PATHS.items()
        },
    }

    PROCESSED_DATA_DIRECTORY.mkdir(parents=True, exist_ok=True)
    SPLITS_DIRECTORY.mkdir(parents=True, exist_ok=True)
    prepared.to_csv(MODELING_DATASET_PATH, index=False)
    splits["train"].to_csv(TRAIN_SPLIT_PATH, index=False)
    splits["validation"].to_csv(VALIDATION_SPLIT_PATH, index=False)
    splits["test"].to_csv(TEST_SPLIT_PATH, index=False)
    save_json(mapping_document, LABEL_MAPPING_PATH)
    save_json(report, PREPARATION_REPORT_PATH)
    for path in OUTPUT_PATHS.values():
        require_nonempty_file(path)

    print_summary(
        total_rows=len(prepared),
        number_of_categories=len(category_to_label),
        splits=splits,
        rare_category_count=rare_categories[
            "number_of_categories_requiring_special_handling"
        ],
    )


if __name__ == "__main__":
    main()
