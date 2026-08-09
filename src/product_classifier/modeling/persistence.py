"""Classifier artifact persistence helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib

from product_classifier.config import (
    CALIBRATION_ARTIFACT_PATH,
    CLASSIFIER_METADATA_PATH,
    CLASSIFIER_PATH,
    DECISION_POLICY_PATH,
    EMBEDDING_METADATA_PATH,
    LABEL_MAPPING_PATH,
)
from product_classifier.utils.io import load_json


@dataclass(frozen=True)
class InferenceArtifacts:
    """Loaded production artifacts required by the reusable predictor."""

    classifier: Any
    classifier_metadata: dict[str, Any]
    calibration: dict[str, Any]
    decision_policy: dict[str, Any]
    label_mapping: dict[str, Any]
    embedding_metadata: dict[str, Any]


def save_classifier(estimator: Any, path: Path) -> None:
    """Persist the selected fitted scikit-learn classifier."""

    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(estimator, path)
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"Classifier artifact was not written successfully: {path}")


def load_classifier(path: Path) -> Any:
    """Load a saved classifier for evaluation or future inference."""

    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Classifier artifact is missing or empty: {path}")
    return joblib.load(path)


def load_inference_artifacts(
    classifier_path: Path = CLASSIFIER_PATH,
    classifier_metadata_path: Path = CLASSIFIER_METADATA_PATH,
    calibration_path: Path = CALIBRATION_ARTIFACT_PATH,
    decision_policy_path: Path = DECISION_POLICY_PATH,
    label_mapping_path: Path = LABEL_MAPPING_PATH,
    embedding_metadata_path: Path = EMBEDDING_METADATA_PATH,
) -> InferenceArtifacts:
    """Load the classifier and exact metadata/policy bundle used at inference."""

    json_paths = {
        "classifier metadata": classifier_metadata_path,
        "calibration": calibration_path,
        "decision policy": decision_policy_path,
        "label mapping": label_mapping_path,
        "embedding metadata": embedding_metadata_path,
    }
    for name, path in json_paths.items():
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Required {name} artifact is missing or empty: {path}")

    return InferenceArtifacts(
        classifier=load_classifier(classifier_path),
        classifier_metadata=load_json(classifier_metadata_path),
        calibration=load_json(calibration_path),
        decision_policy=load_json(decision_policy_path),
        label_mapping=load_json(label_mapping_path),
        embedding_metadata=load_json(embedding_metadata_path),
    )
