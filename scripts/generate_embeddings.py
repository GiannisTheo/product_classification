#!/usr/bin/env python3
"""Generate normalized frozen-model embeddings for the existing data splits."""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT_FOR_IMPORTS = Path(__file__).resolve().parents[1]
SRC_DIRECTORY = PROJECT_ROOT_FOR_IMPORTS / "src"
if str(SRC_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SRC_DIRECTORY))

import numpy as np
import pandas as pd

from product_classifier.config import (
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_DEVICE,
    EMBEDDING_METADATA_PATH,
    EMBEDDING_MODEL_NAME,
    EMBEDDING_NORM_SAMPLE_SIZE,
    EMBEDDINGS_DIRECTORY,
    LABEL_COLUMN,
    MODEL_TEXT_COLUMN,
    NORMALIZE_EMBEDDINGS,
    PROJECT_ROOT,
    TARGET_COLUMN,
    TEST_EMBEDDINGS_PATH,
    TEST_LABELS_PATH,
    TEST_SPLIT_PATH,
    TRAIN_EMBEDDINGS_PATH,
    TRAIN_LABELS_PATH,
    TRAIN_SPLIT_PATH,
    VALIDATION_EMBEDDINGS_PATH,
    VALIDATION_LABELS_PATH,
    VALIDATION_SPLIT_PATH,
)
from product_classifier.embeddings.encoder import (
    encode_texts,
    encoder_metadata,
    load_encoder,
    validate_cpu_only_environment,
)
from product_classifier.utils.io import require_nonempty_file, save_json


SPLIT_ARTIFACTS = (
    (
        "train",
        TRAIN_SPLIT_PATH,
        TRAIN_EMBEDDINGS_PATH,
        TRAIN_LABELS_PATH,
    ),
    (
        "validation",
        VALIDATION_SPLIT_PATH,
        VALIDATION_EMBEDDINGS_PATH,
        VALIDATION_LABELS_PATH,
    ),
    (
        "test",
        TEST_SPLIT_PATH,
        TEST_EMBEDDINGS_PATH,
        TEST_LABELS_PATH,
    ),
)
OUTPUT_PATHS = tuple(
    path
    for _, _, embedding_path, label_path in SPLIT_ARTIFACTS
    for path in (embedding_path, label_path)
) + (EMBEDDING_METADATA_PATH,)


def parse_args() -> argparse.Namespace:
    """Parse the intentional-regeneration flag."""

    parser = argparse.ArgumentParser(
        description="Generate CPU-only frozen Sentence Transformer embeddings."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Intentionally overwrite existing embedding artifacts.",
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    """Calculate a file hash without loading the whole file into memory."""

    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for chunk in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def refuse_accidental_overwrite(force: bool) -> None:
    """Require --force when any generated embedding artifact already exists."""

    existing = [path for path in OUTPUT_PATHS if path.exists()]
    if existing and not force:
        listed = "\n".join(
            f"  - {path.relative_to(PROJECT_ROOT)}" for path in existing
        )
        raise SystemExit(
            "Embedding artifacts already exist and will not be overwritten:\n"
            f"{listed}\nRun with --force to intentionally regenerate them."
        )


def load_and_validate_split(path: Path, split_name: str) -> pd.DataFrame:
    """Load only the established embedding input contract in source row order."""

    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {split_name} split: {path}. Run scripts/prepare_model_data.py."
        )
    header = pd.read_csv(path, nrows=0).columns.tolist()
    required = [MODEL_TEXT_COLUMN, LABEL_COLUMN, TARGET_COLUMN]
    missing = [column for column in required if column not in header]
    if missing:
        raise ValueError(f"{split_name} split is missing columns: {missing}")

    dataframe = pd.read_csv(
        path,
        usecols=required,
        keep_default_na=False,
        low_memory=False,
    )
    if dataframe.empty:
        raise ValueError(f"{split_name} split contains no rows.")
    if dataframe[MODEL_TEXT_COLUMN].isna().any():
        raise ValueError(f"{split_name} contains missing model_text values.")
    if dataframe[MODEL_TEXT_COLUMN].astype(str).str.strip().eq("").any():
        raise ValueError(f"{split_name} contains empty model_text values.")
    if dataframe[LABEL_COLUMN].isna().any():
        raise ValueError(f"{split_name} contains missing labels.")
    if dataframe[TARGET_COLUMN].isna().any():
        raise ValueError(f"{split_name} contains missing categories.")
    if not pd.api.types.is_integer_dtype(dataframe[LABEL_COLUMN].dtype):
        raise ValueError(f"{split_name} labels are not normalized integers.")
    return dataframe


def sampled_norm_statistics(embeddings: np.ndarray) -> dict[str, Any]:
    """Validate approximately unit L2 norms on a deterministic row sample."""

    sample_size = min(EMBEDDING_NORM_SAMPLE_SIZE, len(embeddings))
    sample_indices = np.linspace(
        0, len(embeddings) - 1, num=sample_size, dtype=np.int64
    )
    norms = np.linalg.norm(embeddings[sample_indices], axis=1)
    minimum = float(norms.min())
    maximum = float(norms.max())
    mean = float(norms.mean())
    passed = bool(np.allclose(norms, 1.0, rtol=1e-4, atol=1e-4))
    if not passed:
        raise RuntimeError(
            "Embedding normalization check failed: "
            f"sampled norms ranged from {minimum:.6f} to {maximum:.6f}."
        )
    return {
        "sample_size": int(sample_size),
        "minimum_l2_norm": minimum,
        "maximum_l2_norm": maximum,
        "mean_l2_norm": mean,
        "approximately_unit_norm": True,
    }


def validate_and_save_split(
    split_name: str,
    dataframe: pd.DataFrame,
    embeddings: np.ndarray,
    embedding_path: Path,
    label_path: Path,
    source_hash: str,
    encoding_seconds: float,
) -> dict[str, Any]:
    """Validate, save, reload, and revalidate aligned split arrays."""

    labels = dataframe[LABEL_COLUMN].to_numpy(dtype=np.int64, copy=True)
    if len(dataframe) != len(embeddings) or len(embeddings) != len(labels):
        raise RuntimeError(
            f"{split_name} row mismatch: CSV={len(dataframe)}, "
            f"embeddings={len(embeddings)}, labels={len(labels)}."
        )
    if embeddings.ndim != 2:
        raise RuntimeError(f"{split_name} embeddings are not a matrix: {embeddings.shape}")

    nan_count = int(np.isnan(embeddings).sum())
    infinite_count = int(np.isinf(embeddings).sum())
    if nan_count or infinite_count:
        raise RuntimeError(
            f"{split_name} embeddings contain {nan_count} NaNs and "
            f"{infinite_count} infinite values."
        )
    norm_statistics = sampled_norm_statistics(embeddings)

    np.save(embedding_path, embeddings, allow_pickle=False)
    np.save(label_path, labels, allow_pickle=False)
    reloaded_embeddings = np.load(embedding_path, mmap_mode="r", allow_pickle=False)
    reloaded_labels = np.load(label_path, mmap_mode="r", allow_pickle=False)

    row_alignment = bool(len(dataframe) == len(reloaded_embeddings) == len(reloaded_labels))
    label_alignment = bool(
        np.array_equal(reloaded_labels, dataframe[LABEL_COLUMN].to_numpy())
    )
    if not row_alignment or not label_alignment:
        raise RuntimeError(f"Saved {split_name} arrays failed row/label alignment checks.")

    return {
        "source_csv": str(
            next(path for name, path, _, _ in SPLIT_ARTIFACTS if name == split_name)
            .relative_to(PROJECT_ROOT)
        ),
        "source_csv_sha256": source_hash,
        "rows": int(len(dataframe)),
        "embedding_path": str(embedding_path.relative_to(PROJECT_ROOT)),
        "label_path": str(label_path.relative_to(PROJECT_ROOT)),
        "embedding_shape": [int(value) for value in reloaded_embeddings.shape],
        "label_shape": [int(value) for value in reloaded_labels.shape],
        "embedding_dtype": str(reloaded_embeddings.dtype),
        "label_dtype": str(reloaded_labels.dtype),
        "encoding_seconds": float(encoding_seconds),
        "texts_per_second": float(len(dataframe) / encoding_seconds),
        "nan_count": nan_count,
        "infinite_count": infinite_count,
        "normalization_check": norm_statistics,
        "row_alignment_passed": row_alignment,
        "label_alignment_passed": label_alignment,
    }


def print_header() -> None:
    """Print the fixed embedding configuration."""

    print("Embedding generation")
    print("--------------------")
    print(f"Model: {EMBEDDING_MODEL_NAME}")
    print("Execution: CPU only")
    print(f"Batch size: {EMBEDDING_BATCH_SIZE}")
    print()


def print_summary(metadata: dict[str, Any]) -> None:
    """Print concise generation timings and validation results."""

    print()
    print(f"Embedding dimension: {metadata['embedding_dimension']}")
    for split_name in ("train", "validation", "test"):
        split = metadata["splits"][split_name]
        print(
            f"{split_name.title()}: {split['rows']:,} products, "
            f"shape={tuple(split['embedding_shape'])}, "
            f"time={split['encoding_seconds']:.1f}s, "
            f"throughput={split['texts_per_second']:.1f} texts/s"
        )
    validation = metadata["validation_checks"]
    print()
    print("Validation checks:")
    print(f"NaNs: {validation['total_nan_count']}")
    print(f"Infinite values: {validation['total_infinite_count']}")
    print(
        "Mean sampled L2 norm: "
        f"{validation['overall_mean_sampled_l2_norm']:.6f}"
    )
    print("Row alignment: OK")
    print("Label alignment: OK")
    print()
    print("Environment:")
    print(f"PyTorch: {metadata['environment']['torch_version']}")
    print(
        "Sentence Transformers: "
        f"{metadata['environment']['sentence_transformers_version']}"
    )
    print("Device: CPU")
    print("CUDA used: No")
    print()
    print(f"Saved embeddings to: {EMBEDDINGS_DIRECTORY.relative_to(PROJECT_ROOT)}/")


def main() -> None:
    """Generate and validate each existing split without changing its order."""

    args = parse_args()
    refuse_accidental_overwrite(args.force)
    EMBEDDINGS_DIRECTORY.mkdir(parents=True, exist_ok=True)
    print_header()

    source_hashes = {
        split_name: sha256_file(split_path)
        for split_name, split_path, _, _ in SPLIT_ARTIFACTS
    }
    total_start = time.perf_counter()
    model_load_start = time.perf_counter()
    environment = validate_cpu_only_environment()
    model = load_encoder()
    model_load_seconds = time.perf_counter() - model_load_start
    model_details = encoder_metadata(model)
    if not model_details["all_parameters_frozen"] or not model_details["evaluation_mode"]:
        raise RuntimeError("The pretrained encoder is not fully frozen in evaluation mode.")

    split_metadata: dict[str, Any] = {}
    dimensions = set()
    for split_name, split_path, embedding_path, label_path in SPLIT_ARTIFACTS:
        dataframe = load_and_validate_split(split_path, split_name)
        texts = dataframe[MODEL_TEXT_COLUMN].astype(str).tolist()
        encoding_start = time.perf_counter()
        embeddings = encode_texts(
            texts,
            model=model,
            batch_size=EMBEDDING_BATCH_SIZE,
            normalize_embeddings=NORMALIZE_EMBEDDINGS,
            show_progress_bar=True,
        )
        encoding_seconds = time.perf_counter() - encoding_start
        dimensions.add(int(embeddings.shape[1]))
        split_metadata[split_name] = validate_and_save_split(
            split_name,
            dataframe,
            embeddings,
            embedding_path,
            label_path,
            source_hashes[split_name],
            encoding_seconds,
        )
        del embeddings, dataframe, texts

    if len(dimensions) != 1:
        raise RuntimeError(f"Embedding dimensions differ across splits: {dimensions}")
    embedding_dimension = dimensions.pop()
    if embedding_dimension != model_details["embedding_dimension"]:
        raise RuntimeError(
            "Generated embedding dimension does not match the encoder metadata: "
            f"{embedding_dimension} versus {model_details['embedding_dimension']}."
        )

    hashes_after = {
        split_name: sha256_file(split_path)
        for split_name, split_path, _, _ in SPLIT_ARTIFACTS
    }
    if source_hashes != hashes_after:
        raise RuntimeError("One or more source split CSV files changed during generation.")

    total_seconds = time.perf_counter() - total_start
    total_texts = sum(split["rows"] for split in split_metadata.values())
    encoding_seconds = sum(
        split["encoding_seconds"] for split in split_metadata.values()
    )
    all_norm_means = [
        split["normalization_check"]["mean_l2_norm"]
        for split in split_metadata.values()
    ]
    metadata = {
        "generation_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_name": EMBEDDING_MODEL_NAME,
        "model_revision": model_details["model_revision"],
        "embedding_dimension": embedding_dimension,
        "embedding_dtype": split_metadata["train"]["embedding_dtype"],
        "normalized_embeddings": NORMALIZE_EMBEDDINGS,
        "batch_size": EMBEDDING_BATCH_SIZE,
        "text_column": MODEL_TEXT_COLUMN,
        "model": model_details,
        "execution": {
            "device": EMBEDDING_DEVICE,
            "cpu_only": True,
            "cuda_used": False,
            "frozen_feature_extraction": True,
            "fine_tuning_performed": False,
            "gradient_updates_performed": False,
        },
        "environment": environment,
        "timing": {
            "model_load_seconds": float(model_load_seconds),
            "total_encoding_seconds": float(encoding_seconds),
            "total_wall_clock_seconds": float(total_seconds),
            "number_of_texts_encoded": int(total_texts),
            "encoding_texts_per_second": float(total_texts / encoding_seconds),
            "wall_clock_texts_per_second": float(total_texts / total_seconds),
        },
        "splits": split_metadata,
        "validation_checks": {
            "consistent_embedding_dimension": True,
            "all_embeddings_finite": True,
            "all_sampled_norms_approximately_one": True,
            "all_row_alignments_passed": True,
            "all_label_alignments_passed": True,
            "source_split_csv_files_unchanged": True,
            "total_nan_count": int(
                sum(split["nan_count"] for split in split_metadata.values())
            ),
            "total_infinite_count": int(
                sum(split["infinite_count"] for split in split_metadata.values())
            ),
            "overall_mean_sampled_l2_norm": float(np.mean(all_norm_means)),
        },
    }
    save_json(metadata, EMBEDDING_METADATA_PATH)
    for path in OUTPUT_PATHS:
        require_nonempty_file(path)
    print_summary(metadata)


if __name__ == "__main__":
    main()
