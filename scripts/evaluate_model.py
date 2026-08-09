#!/usr/bin/env python3
"""Freeze validation-derived safeguards, then evaluate the untouched test set."""

from __future__ import annotations

import hashlib
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT_FOR_IMPORTS = Path(__file__).resolve().parents[1]
SRC_DIRECTORY = PROJECT_ROOT_FOR_IMPORTS / "src"
if str(SRC_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SRC_DIRECTORY))

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from product_classifier.config import (
    BRAND_ERROR_ANALYSIS_PATH,
    CALIBRATION_ARTIFACT_PATH,
    CLASSIFIER_METADATA_PATH,
    CLASSIFIER_PATH,
    DECISION_POLICY_PATH,
    EMBEDDING_METADATA_PATH,
    ERROR_EXAMPLES_PATH,
    FIELD_AVAILABILITY_ANALYSIS_PATH,
    FINAL_ANALYSIS_REPORT_PATH,
    FINAL_EVALUATION_FIGURES_DIRECTORY,
    FINAL_EVALUATION_REPORT_DIRECTORY,
    FINAL_METRICS_PATH,
    HIGH_CONFIDENCE_ERRORS_PATH,
    LABEL_COLUMN,
    LABEL_MAPPING_PATH,
    MANUAL_REVIEW_EXAMPLES_PATH,
    MARGIN_ANALYSIS_PATH,
    MODEL_SELECTION_PATH,
    PROJECT_ROOT,
    TARGET_COLUMN,
    TEST_CATEGORY_PERFORMANCE_PATH,
    TEST_CONFUSION_MATRIX_PATH,
    TEST_EMBEDDINGS_PATH,
    TEST_LABELS_PATH,
    TEST_NORMALIZED_CONFUSION_MATRIX_PATH,
    TEST_PREDICTIONS_PATH,
    TEST_SPLIT_PATH,
    TEST_TOP_CONFUSIONS_PATH,
    TEXT_LENGTH_ANALYSIS_PATH,
    THRESHOLD_ANALYSIS_PATH,
    TRAIN_LABELS_PATH,
    VALIDATION_CALIBRATION_PATH,
    VALIDATION_CONFIDENCE_PATH,
    VALIDATION_EMBEDDINGS_PATH,
    VALIDATION_LABELS_PATH,
    VALIDATION_PREDICTIONS_PATH,
    VALIDATION_SPLIT_PATH,
)
from product_classifier.modeling.calibration import (
    apply_temperature,
    calibration_metrics,
    calibration_table,
    choose_calibration,
    fit_temperature,
)
from product_classifier.modeling.error_analysis import (
    add_content_features,
    brand_error_analysis,
    category_performance_analysis,
    derive_failure_modes,
    detailed_confusions,
    field_availability_analysis,
    representative_error_examples,
    text_length_analysis,
)
from product_classifier.modeling.evaluation import validation_metrics
from product_classifier.modeling.persistence import load_classifier
from product_classifier.modeling.reporting import (
    build_analysis_report,
    create_evaluation_figures,
)
from product_classifier.modeling.uncertainty import (
    apply_decision_policy,
    margin_analysis,
    probability_diagnostics,
    safeguard_metrics,
    select_confidence_threshold,
    select_margin_policy,
    threshold_analysis,
)
from product_classifier.utils.io import load_json, require_nonempty_file, save_json


CALIBRATION_FRACTION = 0.50
CALIBRATION_BINS = 10
TARGET_ACCEPTED_ACCURACY = 0.99
MINIMUM_MEANINGFUL_COVERAGE = 0.80
CONFIDENCE_THRESHOLDS = np.round(np.arange(0.50, 1.00, 0.01), 2)
MARGIN_THRESHOLDS = np.round(np.arange(0.00, 0.96, 0.01), 2)
REQUIRED_PRODUCT_COLUMNS = [
    "product_name",
    "product_description",
    "features",
    "brand",
    TARGET_COLUMN,
    LABEL_COLUMN,
    "model_text",
]


def relative_path(path: Path) -> str:
    return str(path.relative_to(PROJECT_ROOT))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for chunk in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_paths(paths: list[Path]) -> None:
    for path in paths:
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Required evaluation input is missing: {path}")


def load_validation_contract() -> dict[str, Any]:
    """Load model-development artifacts without touching any test artifact."""

    _require_paths(
        [
            CLASSIFIER_PATH,
            CLASSIFIER_METADATA_PATH,
            MODEL_SELECTION_PATH,
            LABEL_MAPPING_PATH,
            EMBEDDING_METADATA_PATH,
            VALIDATION_EMBEDDINGS_PATH,
            VALIDATION_LABELS_PATH,
            VALIDATION_SPLIT_PATH,
            VALIDATION_PREDICTIONS_PATH,
            TRAIN_LABELS_PATH,
        ]
    )
    classifier = load_classifier(CLASSIFIER_PATH)
    classifier_metadata = load_json(CLASSIFIER_METADATA_PATH)
    model_selection = load_json(MODEL_SELECTION_PATH)
    mapping = load_json(LABEL_MAPPING_PATH)
    embedding_metadata = load_json(EMBEDDING_METADATA_PATH)
    validation_features = np.load(
        VALIDATION_EMBEDDINGS_PATH, mmap_mode="r", allow_pickle=False
    )
    validation_labels = np.load(
        VALIDATION_LABELS_PATH, mmap_mode="r", allow_pickle=False
    )
    train_labels = np.load(TRAIN_LABELS_PATH, mmap_mode="r", allow_pickle=False)
    validation_data = pd.read_csv(
        VALIDATION_SPLIT_PATH, keep_default_na=False, low_memory=False
    )
    previous_predictions = pd.read_csv(
        VALIDATION_PREDICTIONS_PATH, low_memory=False
    )

    label_to_category = {
        int(label): int(category)
        for label, category in mapping["label_to_category"].items()
    }
    labels = np.asarray(sorted(label_to_category), dtype=np.int64)
    failures: list[str] = []
    if type(classifier).__name__ != classifier_metadata["model_type"]:
        failures.append("loaded model type differs from classifier metadata")
    selected = model_selection["selected_model"]
    if selected["model_type"] != classifier_metadata["model_type"]:
        failures.append("selection and classifier model types differ")
    if selected["parameters"] != classifier_metadata["parameters"]:
        failures.append("selection and classifier hyperparameters differ")
    for parameter, expected in classifier_metadata["parameters"].items():
        if classifier.get_params().get(parameter) != expected:
            failures.append(f"loaded classifier parameter differs: {parameter}")
    if validation_features.ndim != 2 or validation_features.shape[1] != int(
        classifier_metadata["embedding_dimension"]
    ):
        failures.append("validation embedding dimension differs from model metadata")
    if int(embedding_metadata["embedding_dimension"]) != validation_features.shape[1]:
        failures.append("embedding metadata dimension differs from validation array")
    if classifier_metadata["embedding_model"] != embedding_metadata["model_name"]:
        failures.append("classifier and embedding model metadata differ")
    if len(labels) != int(mapping["number_of_labels"]):
        failures.append("label mapping class count is inconsistent")
    if not np.array_equal(np.asarray(classifier.classes_, dtype=np.int64), labels):
        failures.append("classifier class order differs from label mapping")
    if len(validation_data) != len(validation_features) or len(validation_labels) != len(
        validation_features
    ):
        failures.append("validation CSV, labels, and embeddings have different rows")
    missing_columns = [
        column for column in REQUIRED_PRODUCT_COLUMNS if column not in validation_data
    ]
    if missing_columns:
        failures.append(f"validation split is missing columns {missing_columns}")
    if not np.array_equal(
        validation_data[LABEL_COLUMN].to_numpy(dtype=np.int64), validation_labels
    ):
        failures.append("validation CSV labels do not align with saved labels")
    expected_categories = np.asarray(
        [label_to_category[int(label)] for label in validation_labels], dtype=np.int64
    )
    if not np.array_equal(
        validation_data[TARGET_COLUMN].to_numpy(dtype=np.int64), expected_categories
    ):
        failures.append("validation categories differ from the label mapping")
    embedding_split = embedding_metadata["splits"]["validation"]
    if embedding_split["source_csv_sha256"] != sha256_file(VALIDATION_SPLIT_PATH):
        failures.append("validation CSV changed after embedding generation")
    if embedding_split["embedding_shape"] != list(validation_features.shape):
        failures.append("validation embedding shape differs from metadata")
    if failures:
        raise ValueError("Evaluation contract validation failed: " + "; ".join(failures))

    current_predictions = np.asarray(
        classifier.predict(validation_features), dtype=np.int64
    )
    stored_predictions = previous_predictions["predicted_label"].to_numpy(
        dtype=np.int64
    )
    reload_match = bool(np.array_equal(current_predictions, stored_predictions))
    if not reload_match:
        raise RuntimeError(
            "Reloaded classifier does not reproduce stored validation predictions."
        )
    stored_metrics = classifier_metadata["validation_metrics"]
    reproduced_metrics = validation_metrics(validation_labels, current_predictions)
    for name, expected in stored_metrics.items():
        if not np.isclose(reproduced_metrics[name], expected, rtol=0, atol=1e-12):
            raise RuntimeError(f"Reloaded validation metric differs: {name}")
    if not hasattr(classifier, "predict_proba"):
        raise RuntimeError(
            "The selected classifier has no native predict_proba. This project would "
            "require a validation-fitted multiclass calibrator before safeguards; "
            "arbitrary score-to-probability transformations are intentionally refused."
        )
    if not hasattr(classifier, "decision_function"):
        raise RuntimeError(
            "Temperature-scaling analysis requires multiclass decision logits."
        )
    return {
        "classifier": classifier,
        "classifier_metadata": classifier_metadata,
        "model_selection": model_selection,
        "embedding_metadata": embedding_metadata,
        "validation_features": validation_features,
        "validation_labels": validation_labels,
        "validation_data": validation_data,
        "train_labels": train_labels,
        "label_to_category": label_to_category,
        "labels": labels,
        "reload_match": reload_match,
        "reproduced_validation_metrics": reproduced_metrics,
    }


def validation_probability_frame(
    data: pd.DataFrame,
    true_labels: np.ndarray,
    class_order: np.ndarray,
    raw_probabilities: np.ndarray,
    policy_probabilities: np.ndarray,
    subset_roles: np.ndarray,
    label_to_category: dict[int, int],
) -> pd.DataFrame:
    raw = probability_diagnostics(raw_probabilities, class_order)
    selected = probability_diagnostics(policy_probabilities, class_order)
    output = data.copy()
    output.insert(0, "validation_row_index", np.arange(len(output), dtype=np.int64))
    output["validation_role"] = subset_roles
    output["true_label"] = true_labels
    output["true_category"] = [
        label_to_category[int(label)] for label in true_labels
    ]
    output["predicted_label"] = selected["predicted_labels"]
    output["predicted_category"] = [
        label_to_category[int(label)] for label in selected["predicted_labels"]
    ]
    output["correct"] = selected["predicted_labels"] == true_labels
    output["raw_top_probability"] = raw["top_probability"]
    output["calibrated_top_probability"] = selected["top_probability"]
    output["top_probability"] = selected["top_probability"]
    output["second_probability"] = selected["second_probability"]
    output["probability_margin"] = selected["probability_margin"]
    output["prediction_entropy"] = selected["prediction_entropy"]
    return output


def freeze_validation_policy(inputs: dict[str, Any]) -> dict[str, Any]:
    """Make and persist every calibration/safeguard decision before test loading."""

    FINAL_EVALUATION_REPORT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    classifier = inputs["classifier"]
    features = inputs["validation_features"]
    true_labels = np.asarray(inputs["validation_labels"], dtype=np.int64)
    class_order = np.asarray(classifier.classes_, dtype=np.int64)
    all_indices = np.arange(len(true_labels), dtype=np.int64)
    calibration_indices, threshold_indices = train_test_split(
        all_indices,
        train_size=CALIBRATION_FRACTION,
        random_state=int(inputs["classifier_metadata"]["random_seed"]),
        stratify=true_labels,
    )
    subset_roles = np.full(len(true_labels), "threshold_selection", dtype=object)
    subset_roles[calibration_indices] = "temperature_calibration"

    raw_probabilities = np.asarray(classifier.predict_proba(features), dtype=np.float64)
    logits = np.asarray(classifier.decision_function(features), dtype=np.float64)
    if raw_probabilities.shape != logits.shape:
        raise RuntimeError("Classifier probabilities and multiclass logits differ in shape.")
    raw_diagnostics = probability_diagnostics(raw_probabilities, class_order)
    model_predictions = np.asarray(classifier.predict(features), dtype=np.int64)
    if not np.array_equal(raw_diagnostics["predicted_labels"], model_predictions):
        raise RuntimeError("Native probability argmax differs from classifier.predict.")

    fitted = fit_temperature(
        logits[calibration_indices],
        true_labels[calibration_indices],
        class_order,
    )
    scaled_probabilities = apply_temperature(logits, fitted["temperature"])
    raw_selection_metrics = calibration_metrics(
        true_labels[threshold_indices],
        raw_probabilities[threshold_indices],
        class_order,
        bins=CALIBRATION_BINS,
    )
    scaled_selection_metrics = calibration_metrics(
        true_labels[threshold_indices],
        scaled_probabilities[threshold_indices],
        class_order,
        bins=CALIBRATION_BINS,
    )
    calibration_decision = choose_calibration(
        raw_selection_metrics,
        scaled_selection_metrics,
        fitted["temperature"],
    )
    policy_probabilities = (
        scaled_probabilities if calibration_decision["applied"] else raw_probabilities
    )

    raw_table = calibration_table(
        true_labels[threshold_indices],
        raw_probabilities[threshold_indices],
        class_order,
        bins=CALIBRATION_BINS,
    )
    raw_table["probability_source"] = "raw"
    scaled_table = calibration_table(
        true_labels[threshold_indices],
        scaled_probabilities[threshold_indices],
        class_order,
        bins=CALIBRATION_BINS,
    )
    scaled_table["probability_source"] = "temperature_scaled_candidate"
    calibration_frame = pd.concat([raw_table, scaled_table], ignore_index=True)
    calibration_frame.to_csv(VALIDATION_CALIBRATION_PATH, index=False)

    confidence_frame = validation_probability_frame(
        inputs["validation_data"],
        true_labels,
        class_order,
        raw_probabilities,
        policy_probabilities,
        subset_roles,
        inputs["label_to_category"],
    )
    confidence_frame.to_csv(VALIDATION_CONFIDENCE_PATH, index=False)

    threshold_frame = threshold_analysis(
        true_labels[threshold_indices],
        policy_probabilities[threshold_indices],
        class_order,
        CONFIDENCE_THRESHOLDS,
    )
    threshold_frame.to_csv(THRESHOLD_ANALYSIS_PATH, index=False)
    probability_policy = select_confidence_threshold(
        threshold_frame,
        target_accuracy=TARGET_ACCEPTED_ACCURACY,
        minimum_coverage=MINIMUM_MEANINGFUL_COVERAGE,
    )
    margin_frame = margin_analysis(
        true_labels[threshold_indices],
        policy_probabilities[threshold_indices],
        class_order,
        probability_policy["confidence_threshold"],
        MARGIN_THRESHOLDS,
    )
    margin_frame.to_csv(MARGIN_ANALYSIS_PATH, index=False)
    margin_policy = select_margin_policy(margin_frame, probability_policy)

    timestamp = datetime.now(timezone.utc).isoformat()
    calibration_artifact = {
        "creation_timestamp_utc": timestamp,
        "method": calibration_decision["method"],
        "applied": calibration_decision["applied"],
        "temperature": calibration_decision["temperature"],
        "fitted_temperature_considered": fitted["temperature"],
        "class_order": class_order.tolist(),
        "fit_source": "validation_temperature_calibration_subset",
        "decision_source": "validation_threshold_selection_subset",
        "validation_partition": {
            "random_seed": int(inputs["classifier_metadata"]["random_seed"]),
            "stratified": True,
            "calibration_rows": int(len(calibration_indices)),
            "threshold_selection_rows": int(len(threshold_indices)),
            "overlap_rows": 0,
        },
        "fit_diagnostics": fitted,
        "selection_subset_metrics": {
            "raw": raw_selection_metrics,
            "temperature_scaled": scaled_selection_metrics,
        },
        "decision": calibration_decision,
        "test_data_used": False,
    }
    save_json(calibration_artifact, CALIBRATION_ARTIFACT_PATH)

    decision_policy = {
        "creation_timestamp_utc": timestamp,
        "confidence_source": (
            "temperature_scaled_probability"
            if calibration_decision["applied"]
            else "native_predict_proba"
        ),
        "confidence_threshold": probability_policy["confidence_threshold"],
        "use_margin_threshold": margin_policy["use_margin_threshold"],
        "margin_threshold": margin_policy["margin_threshold"],
        "accepted_decision": "AUTO_ACCEPT",
        "rejected_decision": "MANUAL_REVIEW",
        "selection_source": "validation_threshold_selection_subset",
        "selection_criterion": probability_policy["selection_criterion"],
        "operating_target": {
            "accepted_accuracy": TARGET_ACCEPTED_ACCURACY,
            "minimum_coverage": MINIMUM_MEANINGFUL_COVERAGE,
            "rationale": (
                "Chosen after inspecting the validation confidence-risk curve: 99% "
                "accepted accuracy was attainable while preserving more than 95% "
                "automation coverage."
            ),
        },
        "validation_probability_only_operating_point": probability_policy,
        "margin_decision_reason": margin_policy["decision_reason"],
        "margin_validation_analysis": margin_policy,
        "calibration_artifact": relative_path(CALIBRATION_ARTIFACT_PATH),
        "test_data_used": False,
        "policy_frozen_before_test_load": True,
    }
    save_json(decision_policy, DECISION_POLICY_PATH)
    require_nonempty_file(CALIBRATION_ARTIFACT_PATH)
    require_nonempty_file(DECISION_POLICY_PATH)
    # Reload the exact persisted policy that downstream inference will consume.
    frozen_policy = load_json(DECISION_POLICY_PATH)
    frozen_calibration = load_json(CALIBRATION_ARTIFACT_PATH)
    decisions = apply_decision_policy(
        policy_probabilities[threshold_indices], class_order, frozen_policy
    )
    validation_safeguard = safeguard_metrics(
        true_labels[threshold_indices],
        probability_diagnostics(
            policy_probabilities[threshold_indices], class_order
        )["predicted_labels"],
        decisions,
    )
    return {
        "policy": frozen_policy,
        "calibration": frozen_calibration,
        "validation_safeguard": validation_safeguard,
        "calibration_frame": calibration_frame,
        "threshold_frame": threshold_frame,
        "margin_frame": margin_frame,
        "calibration_indices": calibration_indices,
        "threshold_indices": threshold_indices,
    }


def load_test_contract(inputs: dict[str, Any]) -> dict[str, Any]:
    """Load the test set only after the validation policy exists on disk."""

    require_nonempty_file(CALIBRATION_ARTIFACT_PATH)
    require_nonempty_file(DECISION_POLICY_PATH)
    policy = load_json(DECISION_POLICY_PATH)
    if not policy.get("policy_frozen_before_test_load") or policy.get(
        "selection_source"
    ) != "validation_threshold_selection_subset":
        raise RuntimeError("A valid validation-frozen decision policy is required.")
    _require_paths([TEST_EMBEDDINGS_PATH, TEST_LABELS_PATH, TEST_SPLIT_PATH])
    features = np.load(TEST_EMBEDDINGS_PATH, mmap_mode="r", allow_pickle=False)
    labels = np.load(TEST_LABELS_PATH, mmap_mode="r", allow_pickle=False)
    data = pd.read_csv(TEST_SPLIT_PATH, keep_default_na=False, low_memory=False)
    failures: list[str] = []
    if features.ndim != 2 or features.shape[1] != int(
        inputs["classifier_metadata"]["embedding_dimension"]
    ):
        failures.append("test embedding dimension differs from the classifier")
    if len(data) != len(features) or len(labels) != len(features):
        failures.append("test CSV, labels, and embeddings have different rows")
    missing_columns = [column for column in REQUIRED_PRODUCT_COLUMNS if column not in data]
    if missing_columns:
        failures.append(f"test split is missing columns {missing_columns}")
    if not np.array_equal(data[LABEL_COLUMN].to_numpy(dtype=np.int64), labels):
        failures.append("test CSV labels do not align with test_labels.npy")
    expected_categories = np.asarray(
        [inputs["label_to_category"][int(label)] for label in labels], dtype=np.int64
    )
    if not np.array_equal(
        data[TARGET_COLUMN].to_numpy(dtype=np.int64), expected_categories
    ):
        failures.append("test categories differ from the label mapping")
    metadata = inputs["embedding_metadata"]["splits"]["test"]
    if metadata["source_csv_sha256"] != sha256_file(TEST_SPLIT_PATH):
        failures.append("test CSV changed after embedding generation")
    if metadata["embedding_shape"] != list(features.shape):
        failures.append("test embedding shape differs from metadata")
    if failures:
        raise ValueError("Test contract validation failed: " + "; ".join(failures))
    return {"features": features, "labels": labels, "data": data}


def test_prediction_frame(
    data: pd.DataFrame,
    true_labels: np.ndarray,
    class_order: np.ndarray,
    raw_probabilities: np.ndarray,
    policy_probabilities: np.ndarray,
    decisions: np.ndarray,
    label_to_category: dict[int, int],
) -> pd.DataFrame:
    raw = probability_diagnostics(raw_probabilities, class_order)
    selected = probability_diagnostics(policy_probabilities, class_order)
    frame = data.copy()
    frame.insert(0, "test_row_index", np.arange(len(frame), dtype=np.int64))
    frame["true_label"] = true_labels
    frame["true_category"] = [label_to_category[int(label)] for label in true_labels]
    frame["predicted_label"] = selected["predicted_labels"]
    frame["predicted_category"] = [
        label_to_category[int(label)] for label in selected["predicted_labels"]
    ]
    frame["correct"] = selected["predicted_labels"] == true_labels
    frame["raw_top_probability"] = raw["top_probability"]
    frame["calibrated_top_probability"] = selected["top_probability"]
    frame["top_probability"] = selected["top_probability"]
    frame["second_probability"] = selected["second_probability"]
    frame["probability_margin"] = selected["probability_margin"]
    frame["prediction_entropy"] = selected["prediction_entropy"]
    frame["decision"] = decisions
    frame["accepted_automatically"] = decisions == "AUTO_ACCEPT"
    return frame


def evaluate_test_once(
    inputs: dict[str, Any], validation_result: dict[str, Any]
) -> dict[str, Any]:
    """Apply the already-persisted artifacts to the final test data."""

    test = load_test_contract(inputs)
    classifier = inputs["classifier"]
    class_order = np.asarray(classifier.classes_, dtype=np.int64)
    raw_probabilities = np.asarray(
        classifier.predict_proba(test["features"]), dtype=np.float64
    )
    calibration = validation_result["calibration"]
    if calibration["applied"]:
        logits = np.asarray(
            classifier.decision_function(test["features"]), dtype=np.float64
        )
        policy_probabilities = apply_temperature(logits, calibration["temperature"])
    else:
        policy_probabilities = raw_probabilities
    diagnostics = probability_diagnostics(policy_probabilities, class_order)
    model_predictions = np.asarray(classifier.predict(test["features"]), dtype=np.int64)
    if not np.array_equal(diagnostics["predicted_labels"], model_predictions):
        raise RuntimeError("Final probability argmax differs from classifier.predict.")
    decisions = apply_decision_policy(
        policy_probabilities, class_order, validation_result["policy"]
    )
    frame = test_prediction_frame(
        test["data"],
        np.asarray(test["labels"], dtype=np.int64),
        class_order,
        raw_probabilities,
        policy_probabilities,
        decisions,
        inputs["label_to_category"],
    )
    frame = add_content_features(frame)
    frame.to_csv(TEST_PREDICTIONS_PATH, index=False)
    aggregate_metrics = validation_metrics(test["labels"], model_predictions)
    safeguard = safeguard_metrics(test["labels"], model_predictions, decisions)
    return {
        "frame": frame,
        "test_rows": int(len(test["labels"])),
        "metrics": aggregate_metrics,
        "safeguard": safeguard,
    }


def save_error_analysis(
    test_result: dict[str, Any], inputs: dict[str, Any]
) -> dict[str, Any]:
    frame = test_result["frame"]
    labels = inputs["labels"]
    matrix, normalized_matrix, top_confusions = detailed_confusions(
        frame, labels, inputs["label_to_category"]
    )
    matrix.to_csv(TEST_CONFUSION_MATRIX_PATH, index=False)
    normalized_matrix.to_csv(TEST_NORMALIZED_CONFUSION_MATRIX_PATH, index=False)
    top_confusions.to_csv(TEST_TOP_CONFUSIONS_PATH, index=False)

    category_performance, support_relationship = category_performance_analysis(
        frame,
        inputs["train_labels"],
        labels,
        inputs["label_to_category"],
    )
    category_performance.to_csv(TEST_CATEGORY_PERFORMANCE_PATH, index=False)
    field_frame = field_availability_analysis(frame)
    field_frame.to_csv(FIELD_AVAILABILITY_ANALYSIS_PATH, index=False)
    length_frame = text_length_analysis(frame)
    length_frame.to_csv(TEXT_LENGTH_ANALYSIS_PATH, index=False)
    brand_frame = brand_error_analysis(frame)
    brand_frame.to_csv(BRAND_ERROR_ANALYSIS_PATH, index=False)

    high_confidence_errors = frame[
        (~frame["correct"]) & frame["accepted_automatically"]
    ].sort_values(["top_probability", "probability_margin"], ascending=False)
    high_confidence_errors.to_csv(HIGH_CONFIDENCE_ERRORS_PATH, index=False)
    manual_review = frame[~frame["accepted_automatically"]].sort_values(
        ["top_probability", "probability_margin"], ascending=False
    )
    manual_review.head(100).to_csv(MANUAL_REVIEW_EXAMPLES_PATH, index=False)
    error_examples = representative_error_examples(frame, top_confusions)
    error_examples.to_csv(ERROR_EXAMPLES_PATH, index=False)
    failure_modes = derive_failure_modes(
        frame, top_confusions, category_performance, support_relationship
    )
    if len(failure_modes) != 3:
        raise RuntimeError("Error analysis must identify exactly three failure modes.")
    return {
        "matrix": matrix,
        "normalized_matrix": normalized_matrix,
        "top_confusions": top_confusions,
        "category_performance": category_performance,
        "support_relationship": support_relationship,
        "field_analysis": field_frame,
        "text_length_analysis": length_frame,
        "brand_analysis": brand_frame,
        "high_confidence_errors": high_confidence_errors,
        "manual_review": manual_review,
        "error_examples": error_examples,
        "failure_modes": failure_modes,
    }


def save_final_outputs(
    inputs: dict[str, Any],
    validation_result: dict[str, Any],
    test_result: dict[str, Any],
    error_result: dict[str, Any],
) -> dict[str, Any]:
    figures = create_evaluation_figures(
        FINAL_EVALUATION_FIGURES_DIRECTORY,
        validation_result["calibration_frame"],
        validation_result["threshold_frame"],
        error_result["category_performance"],
        error_result["normalized_matrix"],
        test_result["frame"],
    )
    classifier_metadata = inputs["classifier_metadata"]
    dataset = {
        "train_rows": int(len(inputs["train_labels"])),
        "validation_rows": int(len(inputs["validation_labels"])),
        "calibration_rows": int(len(validation_result["calibration_indices"])),
        "threshold_selection_rows": int(
            len(validation_result["threshold_indices"])
        ),
        "test_rows": test_result["test_rows"],
        "number_of_categories": int(len(inputs["labels"])),
        "embedding_dimension": int(classifier_metadata["embedding_dimension"]),
    }
    model = {
        "model_type": classifier_metadata["model_type"],
        "candidate_id": classifier_metadata["candidate_id"],
        "parameters": classifier_metadata["parameters"],
        "embedding_model": classifier_metadata["embedding_model"],
        "embedding_dimension": classifier_metadata["embedding_dimension"],
        "validation_metrics_reproduced": inputs["reproduced_validation_metrics"],
        "reload_validation_predictions_identical": inputs["reload_match"],
    }
    final_metrics = {
        "creation_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "test_metrics": test_result["metrics"],
        "calibration": validation_result["calibration"],
        "production_safeguard": {
            **validation_result["policy"],
            "validation_operating_point": validation_result[
                "validation_safeguard"
            ],
            "test_operating_point": test_result["safeguard"],
        },
        "dataset": dataset,
        "class_imbalance_analysis": error_result["support_relationship"],
        "top_confusions": error_result["top_confusions"].head(10).to_dict(
            orient="records"
        ),
        "top_failure_modes": error_result["failure_modes"],
        "high_confidence_errors": {
            "count": int(len(error_result["high_confidence_errors"])),
            "automatic_assignment_errors": int(
                test_result["safeguard"]["incorrect_auto_assignments"]
            ),
            "top_20_inspected_in_report_file": True,
        },
        "evaluation_integrity": {
            "test_loaded_after_policy_saved": True,
            "test_predictions_generated_after_policy_frozen": True,
            "test_based_tuning_performed": False,
            "model_retrained": False,
            "embeddings_regenerated": False,
            "transformer_loaded": False,
            "cpu_only": True,
        },
        "figure_paths": [relative_path(path) for path in figures],
    }
    save_json(final_metrics, FINAL_METRICS_PATH)
    report = build_analysis_report(
        model,
        test_result["metrics"],
        error_result["category_performance"],
        validation_result["calibration"],
        validation_result["policy"],
        validation_result["validation_safeguard"],
        test_result["safeguard"],
        error_result["top_confusions"],
        error_result["failure_modes"],
        error_result["support_relationship"],
        error_result["high_confidence_errors"],
        dataset,
    )
    FINAL_ANALYSIS_REPORT_PATH.write_text(report, encoding="utf-8")
    return final_metrics


def verify_outputs() -> None:
    required = [
        CALIBRATION_ARTIFACT_PATH,
        DECISION_POLICY_PATH,
        VALIDATION_CONFIDENCE_PATH,
        VALIDATION_CALIBRATION_PATH,
        THRESHOLD_ANALYSIS_PATH,
        MARGIN_ANALYSIS_PATH,
        TEST_PREDICTIONS_PATH,
        TEST_CONFUSION_MATRIX_PATH,
        TEST_NORMALIZED_CONFUSION_MATRIX_PATH,
        TEST_TOP_CONFUSIONS_PATH,
        TEST_CATEGORY_PERFORMANCE_PATH,
        FIELD_AVAILABILITY_ANALYSIS_PATH,
        TEXT_LENGTH_ANALYSIS_PATH,
        BRAND_ERROR_ANALYSIS_PATH,
        HIGH_CONFIDENCE_ERRORS_PATH,
        MANUAL_REVIEW_EXAMPLES_PATH,
        ERROR_EXAMPLES_PATH,
        FINAL_METRICS_PATH,
        FINAL_ANALYSIS_REPORT_PATH,
    ]
    required.extend(sorted(FINAL_EVALUATION_FIGURES_DIRECTORY.glob("*.png")))
    for path in required:
        require_nonempty_file(path)
    test_predictions = pd.read_csv(TEST_PREDICTIONS_PATH, low_memory=False)
    if len(test_predictions) != int(
        load_json(FINAL_METRICS_PATH)["dataset"]["test_rows"]
    ):
        raise RuntimeError("Saved test predictions do not match final dataset rows.")
    if not np.array_equal(
        test_predictions["test_row_index"].to_numpy(),
        np.arange(len(test_predictions)),
    ):
        raise RuntimeError("Saved test prediction row order is not aligned.")


def print_summary(final_metrics: dict[str, Any]) -> None:
    model = final_metrics["model"]
    metrics = final_metrics["test_metrics"]
    safeguard = final_metrics["production_safeguard"]["test_operating_point"]
    calibration = final_metrics["calibration"]
    policy = final_metrics["production_safeguard"]
    top_confusion = final_metrics["top_confusions"][0]
    raw = calibration["selection_subset_metrics"]["raw"]
    scaled = calibration["selection_subset_metrics"]["temperature_scaled"]
    after = scaled if calibration["applied"] else raw
    print("Final model evaluation")
    print("----------------------")
    print()
    print("Model:")
    print(model["model_type"])
    print()
    print(f"Test rows: {final_metrics['dataset']['test_rows']:,}")
    print(f"Categories: {final_metrics['dataset']['number_of_categories']}")
    print()
    print("Final test performance:")
    print(f"Accuracy:      {metrics['accuracy']:.6f}")
    print(f"Macro F1:      {metrics['macro_f1']:.6f}")
    print(f"Weighted F1:   {metrics['weighted_f1']:.6f}")
    print()
    print("Production safeguard:")
    print(f"Confidence threshold: {policy['confidence_threshold']:.2f}")
    print(f"Coverage:             {100 * safeguard['coverage']:.2f}%")
    print(f"Manual review:        {100 * safeguard['abstention_rate']:.2f}%")
    print(f"Accepted accuracy:    {100 * safeguard['accepted_accuracy']:.2f}%")
    print(
        f"Incorrect auto assignments: {safeguard['incorrect_auto_assignments']}"
    )
    print()
    print(
        "Top confusion: "
        f"{top_confusion['true_category']} -> {top_confusion['predicted_category']} "
        f"({top_confusion['count']})"
    )
    print()
    print("Calibration:")
    print(f"Method:     {calibration['method']}")
    print(f"ECE before: {raw['expected_calibration_error']:.6f}")
    print(f"ECE after:  {after['expected_calibration_error']:.6f}")
    print()
    print("Test set:")
    print("Evaluated once after policy selection")
    print()
    print("Reports saved to:")
    print(f"{relative_path(FINAL_EVALUATION_REPORT_DIRECTORY)}/")


def main() -> None:
    FINAL_EVALUATION_REPORT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    FINAL_EVALUATION_FIGURES_DIRECTORY.mkdir(parents=True, exist_ok=True)
    inputs = load_validation_contract()
    validation_result = freeze_validation_policy(inputs)
    # Hard boundary: this is the first point at which test CSV/arrays are loaded.
    test_result = evaluate_test_once(inputs, validation_result)
    error_result = save_error_analysis(test_result, inputs)
    final_metrics = save_final_outputs(
        inputs, validation_result, test_result, error_result
    )
    verify_outputs()
    print_summary(final_metrics)


if __name__ == "__main__":
    main()
