"""Input validation and CPU-only linear classifier training."""

from __future__ import annotations

import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from product_classifier.config import (
    CLASS_WEIGHT_OPTIONS,
    EMBEDDING_METADATA_PATH,
    EMBEDDING_MODEL_NAME,
    LABEL_MAPPING_PATH,
    LINEAR_SVC_C,
    LINEAR_SVC_MAX_ITER,
    LOGISTIC_REGRESSION_C_VALUES,
    LOGISTIC_REGRESSION_MAX_ITER,
    NORMALIZE_EMBEDDINGS,
    RANDOM_SEED,
    TRAIN_EMBEDDINGS_PATH,
    TRAIN_LABELS_PATH,
    VALIDATION_EMBEDDINGS_PATH,
    VALIDATION_LABELS_PATH,
)
from product_classifier.utils.io import load_json


def _require_input_file(path: Path) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Required modeling input is missing or empty: {path}")


def _validate_feature_matrix(name: str, features: np.ndarray) -> None:
    if features.ndim != 2 or not features.shape[0] or not features.shape[1]:
        raise ValueError(f"{name} embeddings must be a non-empty matrix; got {features.shape}.")
    if not np.issubdtype(features.dtype, np.floating):
        raise ValueError(f"{name} embeddings must be floating point; got {features.dtype}.")
    if not np.isfinite(features).all():
        raise ValueError(f"{name} embeddings contain NaN or infinite values.")


def _validate_labels(name: str, labels: np.ndarray, expected_rows: int) -> None:
    if labels.ndim != 1 or len(labels) != expected_rows:
        raise ValueError(
            f"{name} labels must contain one value per embedding row; "
            f"got {labels.shape} for {expected_rows} rows."
        )
    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(f"{name} labels must be integer encoded; got {labels.dtype}.")


def _validate_embedding_metadata(
    metadata: dict[str, Any],
    train_features: np.ndarray,
    validation_features: np.ndarray,
) -> None:
    failures: list[str] = []
    if metadata.get("model_name") != EMBEDDING_MODEL_NAME:
        failures.append("unexpected embedding model")
    if int(metadata.get("embedding_dimension", -1)) != train_features.shape[1]:
        failures.append("embedding dimension does not match train features")
    if bool(metadata.get("normalized_embeddings")) != NORMALIZE_EMBEDDINGS:
        failures.append("embedding normalization setting is inconsistent")

    model = metadata.get("model", {})
    execution = metadata.get("execution", {})
    if not model.get("all_parameters_frozen"):
        failures.append("embedding metadata does not confirm frozen parameters")
    if model.get("trainable_parameter_count") != 0:
        failures.append("embedding metadata reports trainable encoder parameters")
    if execution.get("device") != "cpu" or execution.get("cuda_used") is not False:
        failures.append("embedding metadata does not confirm CPU-only execution")
    if execution.get("fine_tuning_performed") is not False:
        failures.append("embedding metadata does not confirm absence of fine-tuning")

    for split_name, features in (
        ("train", train_features),
        ("validation", validation_features),
    ):
        split = metadata.get("splits", {}).get(split_name, {})
        expected_shape = [int(value) for value in features.shape]
        if split.get("embedding_shape") != expected_shape:
            failures.append(f"{split_name} shape differs from embedding metadata")
        if split.get("nan_count") != 0 or split.get("infinite_count") != 0:
            failures.append(f"{split_name} metadata reports non-finite embeddings")
        if not split.get("row_alignment_passed") or not split.get(
            "label_alignment_passed"
        ):
            failures.append(f"{split_name} metadata reports failed alignment")

    if train_features.shape[1] != validation_features.shape[1]:
        failures.append("train and validation embedding dimensions differ")
    if failures:
        raise ValueError("Embedding metadata validation failed: " + "; ".join(failures))


def load_and_validate_modeling_inputs() -> dict[str, Any]:
    """Load only train/validation arrays and verify their complete modeling contract.

    The test set is intentionally untouched during model development.
    """

    required_paths = (
        TRAIN_EMBEDDINGS_PATH,
        TRAIN_LABELS_PATH,
        VALIDATION_EMBEDDINGS_PATH,
        VALIDATION_LABELS_PATH,
        EMBEDDING_METADATA_PATH,
        LABEL_MAPPING_PATH,
    )
    for path in required_paths:
        _require_input_file(path)

    train_features = np.load(
        TRAIN_EMBEDDINGS_PATH, mmap_mode="r", allow_pickle=False
    )
    train_labels = np.load(TRAIN_LABELS_PATH, mmap_mode="r", allow_pickle=False)
    validation_features = np.load(
        VALIDATION_EMBEDDINGS_PATH, mmap_mode="r", allow_pickle=False
    )
    validation_labels = np.load(
        VALIDATION_LABELS_PATH, mmap_mode="r", allow_pickle=False
    )
    embedding_metadata = load_json(EMBEDDING_METADATA_PATH)
    mapping_document = load_json(LABEL_MAPPING_PATH)

    _validate_feature_matrix("Train", train_features)
    _validate_feature_matrix("Validation", validation_features)
    _validate_labels("Train", train_labels, len(train_features))
    _validate_labels("Validation", validation_labels, len(validation_features))
    _validate_embedding_metadata(
        embedding_metadata, train_features, validation_features
    )

    train_unique = np.unique(train_labels)
    validation_unique = np.unique(validation_labels)
    if not np.isin(validation_unique, train_unique).all():
        missing = validation_unique[~np.isin(validation_unique, train_unique)].tolist()
        raise ValueError(f"Validation contains labels absent from training: {missing}")

    expected_categories = int(mapping_document.get("number_of_labels", -1))
    label_to_category = {
        int(label): int(category)
        for label, category in mapping_document.get("label_to_category", {}).items()
    }
    expected_labels = np.arange(expected_categories, dtype=np.int64)
    if expected_categories <= 1 or sorted(label_to_category) != expected_labels.tolist():
        raise ValueError("Label mapping must contain consecutive integer labels from zero.")
    if len(train_unique) != expected_categories or not np.array_equal(
        train_unique, expected_labels
    ):
        raise ValueError(
            "Training labels do not match the expected number and range of categories."
        )

    return {
        "train_features": train_features,
        "train_labels": train_labels,
        "validation_features": validation_features,
        "validation_labels": validation_labels,
        "embedding_metadata": embedding_metadata,
        "mapping_document": mapping_document,
        "label_to_category": label_to_category,
    }


def candidate_configurations() -> list[dict[str, Any]]:
    """Return the intentionally small targeted set of linear classifiers."""

    configurations: list[dict[str, Any]] = []
    for regularization in LOGISTIC_REGRESSION_C_VALUES:
        for class_weight in CLASS_WEIGHT_OPTIONS:
            weight_name = "balanced" if class_weight else "unweighted"
            c_name = str(regularization).replace(".", "p")
            configurations.append(
                {
                    "candidate_id": f"logistic_regression_c_{c_name}_{weight_name}",
                    "model_type": "LogisticRegression",
                    "parameters": {
                        "C": float(regularization),
                        "class_weight": class_weight,
                        "solver": "lbfgs",
                        "penalty": "l2",
                        "max_iter": LOGISTIC_REGRESSION_MAX_ITER,
                        "tol": 1e-4,
                        "random_state": RANDOM_SEED,
                    },
                }
            )

    for class_weight in CLASS_WEIGHT_OPTIONS:
        weight_name = "balanced" if class_weight else "unweighted"
        configurations.append(
            {
                "candidate_id": f"linear_svc_c_1p0_{weight_name}",
                "model_type": "LinearSVC",
                "parameters": {
                    "C": LINEAR_SVC_C,
                    "class_weight": class_weight,
                    "penalty": "l2",
                    "loss": "squared_hinge",
                    "dual": "auto",
                    "max_iter": LINEAR_SVC_MAX_ITER,
                    "tol": 1e-4,
                    "random_state": RANDOM_SEED,
                },
            }
        )
    return configurations


def build_estimator(configuration: dict[str, Any]) -> Any:
    """Instantiate a standard scikit-learn CPU classifier."""

    parameters = configuration["parameters"]
    if configuration["model_type"] == "LogisticRegression":
        return LogisticRegression(**parameters)
    if configuration["model_type"] == "LinearSVC":
        return LinearSVC(**parameters)
    raise ValueError(f"Unsupported model type: {configuration['model_type']}")


def fit_candidate(
    configuration: dict[str, Any],
    train_features: np.ndarray,
    train_labels: np.ndarray,
) -> tuple[Any, dict[str, Any]]:
    """Fit one candidate and record timing and any convergence diagnostics."""

    estimator = build_estimator(configuration)
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        estimator.fit(train_features, train_labels)
    fit_seconds = time.perf_counter() - start

    convergence_messages = [
        str(item.message)
        for item in caught
        if issubclass(item.category, ConvergenceWarning)
    ]
    other_warnings = [
        f"{item.category.__name__}: {item.message}"
        for item in caught
        if not issubclass(item.category, ConvergenceWarning)
    ]
    if convergence_messages:
        raise RuntimeError(
            f"{configuration['candidate_id']} did not converge with max_iter="
            f"{configuration['parameters']['max_iter']}: "
            + " | ".join(convergence_messages)
        )

    raw_iterations = getattr(estimator, "n_iter_", None)
    iterations = (
        [int(value) for value in np.atleast_1d(raw_iterations)]
        if raw_iterations is not None
        else []
    )
    return estimator, {
        "fit_seconds": float(fit_seconds),
        "iterations": iterations,
        "convergence_warnings": [],
        "other_warnings": other_warnings,
    }
