"""Dataset discovery, loading, and strict JSON serialization utilities."""

from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from product_classifier.config import PROJECT_ROOT, TARGET_COLUMN


SUPPORTED_DATASET_SUFFIXES = {".csv", ".tsv", ".parquet", ".json", ".jsonl"}

COLUMN_ALIASES = {
    "name": "product_name",
    "product_title": "product_name",
    "title": "product_name",
    "description": "product_description",
    "product_desc": "product_description",
    "feature": "features",
    "product_features": "features",
    "bullet_points": "features",
    "brand_name": "brand",
    "manufacturer": "brand",
    "category_id": TARGET_COLUMN,
    "category_code": TARGET_COLUMN,
    "label": TARGET_COLUMN,
    "product_category": TARGET_COLUMN,
    "target": TARGET_COLUMN,
}


def project_relative_path(path: Path) -> str:
    """Return a stable repository-relative path for metadata and messages."""

    return str(path.relative_to(PROJECT_ROOT))


def sha256_file(path: Path) -> str:
    """Calculate a file hash without loading the whole file into memory."""

    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for chunk in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalized_column_name(column: Any) -> str:
    """Convert a column label to a conservative snake_case comparison name."""

    value = str(column).strip().lower()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    return re.sub(r"_+", "_", value).strip("_")


def inspect_dataset_header(path: Path) -> list[str]:
    """Read only a candidate dataset's header."""

    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path, nrows=0).columns.astype(str).tolist()
    if suffix == ".tsv":
        return pd.read_csv(path, sep="\t", nrows=0).columns.astype(str).tolist()
    if suffix == ".parquet":
        return pd.read_parquet(path).columns.astype(str).tolist()
    if suffix == ".jsonl":
        return pd.read_json(path, lines=True, nrows=1).columns.astype(str).tolist()
    return pd.read_json(path).columns.astype(str).tolist()


def has_target_like_column(columns: Iterable[str]) -> bool:
    """Return whether a header contains the target or a supported alias."""

    normalized = {normalized_column_name(column) for column in columns}
    return TARGET_COLUMN in normalized or any(
        alias in normalized and canonical == TARGET_COLUMN
        for alias, canonical in COLUMN_ALIASES.items()
    )


def identify_dataset(
    project_directory: Path,
    excluded_directories: Iterable[Path] = (),
) -> tuple[Path, dict[str, Any]]:
    """Find the sole target-bearing source dataset below the project directory."""

    excluded = tuple(path.resolve() for path in excluded_directories)
    candidates: list[Path] = []
    for path in project_directory.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_DATASET_SUFFIXES:
            continue
        resolved = path.resolve()
        if any(directory == resolved or directory in resolved.parents for directory in excluded):
            continue
        candidates.append(path)

    candidates = sorted(candidates)
    if not candidates:
        suffixes = ", ".join(sorted(SUPPORTED_DATASET_SUFFIXES))
        raise FileNotFoundError(
            f"No supported dataset was found below {project_directory} ({suffixes})."
        )

    checks: list[dict[str, Any]] = []
    target_candidates: list[Path] = []
    for candidate in candidates:
        try:
            columns = inspect_dataset_header(candidate)
            contains_target = has_target_like_column(columns)
            checks.append(
                {
                    "path": str(candidate.relative_to(project_directory)),
                    "columns": columns,
                    "contains_target_like_column": contains_target,
                }
            )
            if contains_target:
                target_candidates.append(candidate)
        except Exception as error:
            checks.append(
                {
                    "path": str(candidate.relative_to(project_directory)),
                    "header_read_error": f"{type(error).__name__}: {error}",
                    "contains_target_like_column": False,
                }
            )

    if len(target_candidates) == 1:
        selected = target_candidates[0]
        reason = "sole supported file containing a target-like column"
    elif len(candidates) == 1:
        selected = candidates[0]
        reason = "sole supported dataset candidate"
    elif not target_candidates:
        paths = ", ".join(str(path.relative_to(project_directory)) for path in candidates)
        raise ValueError(f"Could not identify a target-bearing dataset among: {paths}")
    else:
        paths = ", ".join(
            str(path.relative_to(project_directory)) for path in target_candidates
        )
        raise ValueError(f"Multiple target-bearing datasets were found: {paths}")

    return selected, {
        "discovery_method": "recursive suffix scan followed by header inspection",
        "selection_reason": reason,
        "selected_path": str(selected.relative_to(project_directory)),
        "candidate_header_checks": checks,
    }


def load_dataset(path: Path, preserve_empty_strings: bool = False) -> pd.DataFrame:
    """Load a supported tabular dataset."""

    suffix = path.suffix.lower()
    csv_options = {"low_memory": False}
    if preserve_empty_strings:
        csv_options["keep_default_na"] = False
    if suffix == ".csv":
        return pd.read_csv(path, **csv_options)
    if suffix == ".tsv":
        return pd.read_csv(path, sep="\t", **csv_options)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".jsonl":
        return pd.read_json(path, lines=True)
    if suffix == ".json":
        return pd.read_json(path)
    raise ValueError(f"Unsupported dataset format: {path.suffix}")


def to_json_serializable(value: Any) -> Any:
    """Recursively convert pandas/NumPy values into strict JSON types."""

    if value is None or value is pd.NA:
        return None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {
            str(to_json_serializable(key)): to_json_serializable(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple, set)):
        return [to_json_serializable(item) for item in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if isinstance(value, str):
        return value
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return str(value)


def load_json(path: Path) -> dict[str, Any]:
    """Load a JSON object from disk."""

    with path.open(encoding="utf-8") as input_file:
        value = json.load(input_file)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return value


def save_json(value: dict[str, Any], path: Path) -> None:
    """Write a strict, human-readable JSON object, creating its parent directory."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as output_file:
        json.dump(
            to_json_serializable(value),
            output_file,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        output_file.write("\n")


def require_nonempty_file(path: Path) -> None:
    """Fail clearly when an expected artifact is missing or empty."""

    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"Expected output was not written successfully: {path}")
