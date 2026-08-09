"""Minimal text construction and product-key normalization utilities."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from product_classifier.config import MODEL_TEXT_COLUMN, MODEL_TEXT_FIELDS


def safe_text_value(value: Any) -> str:
    """Convert one potentially missing value to stripped text."""

    if value is None or value is pd.NA:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def build_product_text(
    row: Mapping[str, Any],
    field_markers: Sequence[tuple[str, str]] = MODEL_TEXT_FIELDS,
) -> str:
    """Build a field-marked natural-language representation for one product."""

    return "\n".join(
        f"{marker} {safe_text_value(row.get(column, ''))}".rstrip()
        for column, marker in field_markers
    )


def add_model_text(
    dataframe: pd.DataFrame,
    field_markers: Sequence[tuple[str, str]] = MODEL_TEXT_FIELDS,
    output_column: str = MODEL_TEXT_COLUMN,
) -> pd.DataFrame:
    """Add model text efficiently while preserving source text case and punctuation."""

    missing_columns = [column for column, _ in field_markers if column not in dataframe]
    if missing_columns:
        raise KeyError(f"Cannot build model text; missing fields: {missing_columns}")

    prepared = dataframe.copy()
    marked_fields = []
    for column, marker in field_markers:
        values = prepared[column].astype("string").fillna("").str.strip()
        marked_fields.append((marker + " " + values).str.rstrip())

    model_text = marked_fields[0]
    for marked_field in marked_fields[1:]:
        model_text = model_text.str.cat(marked_field, sep="\n")
    prepared[output_column] = model_text
    return prepared


def normalize_product_key_field(values: pd.Series) -> pd.Series:
    """Normalize one field only for product identity comparisons."""

    return (
        values.astype("string")
        .fillna("")
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
        .str.lower()
    )


def normalized_product_key_frame(
    dataframe: pd.DataFrame,
    predictor_columns: Sequence[str],
) -> pd.DataFrame:
    """Return normalized product-content fields, excluding the target."""

    missing_columns = [column for column in predictor_columns if column not in dataframe]
    if missing_columns:
        raise KeyError(f"Cannot build product keys; missing fields: {missing_columns}")
    return pd.DataFrame(
        {
            column: normalize_product_key_field(dataframe[column])
            for column in predictor_columns
        },
        index=dataframe.index,
    )
