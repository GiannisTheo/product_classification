#!/usr/bin/env python3
"""Train and select a lightweight classifier using validation data only."""

from __future__ import annotations

import importlib.metadata as importlib_metadata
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

from product_classifier.config import (
    CANDIDATE_CLASSIFICATION_REPORTS_PATH,
    CLASSIFIER_METADATA_PATH,
    CLASSIFIER_PATH,
    LABEL_COLUMN,
    LABEL_MAPPING_PATH,
    LOGISTIC_REGRESSION_NEAR_TIE_TOLERANCE,
    MODEL_COMPARISON_PATH,
    MODEL_SELECTION_METRIC,
    MODEL_SELECTION_PATH,
    MODEL_SELECTION_REPORT_DIRECTORY,
    PROJECT_ROOT,
    RANDOM_SEED,
    TARGET_COLUMN,
    VALIDATION_CATEGORY_PERFORMANCE_PATH,
    VALIDATION_CLASSIFICATION_REPORT_PATH,
    VALIDATION_CONFUSION_MATRIX_PATH,
    VALIDATION_PREDICTIONS_PATH,
    VALIDATION_PROBABILITIES_PATH,
    VALIDATION_SPLIT_PATH,
    VALIDATION_TOP_CONFUSIONS_PATH,
)
from product_classifier.modeling.evaluation import (
    category_performance_frame,
    confusion_outputs,
    per_category_metrics,
    probability_sanity_checks,
    select_candidate,
    validation_metrics,
    validation_prediction_frame,
)
from product_classifier.modeling.persistence import load_classifier, save_classifier
from product_classifier.modeling.training import (
    candidate_configurations,
    fit_candidate,
    load_and_validate_modeling_inputs,
)
from product_classifier.utils.io import require_nonempty_file, save_json


def relative_path(path: Path) -> str:
    return str(path.relative_to(PROJECT_ROOT))


def load_validation_metadata(
    validation_labels: np.ndarray,
    label_to_category: dict[int, int],
) -> pd.DataFrame:
    """Load ordered product fields and verify their established label alignment."""

    if not VALIDATION_SPLIT_PATH.is_file():
        raise FileNotFoundError(f"Missing validation split: {VALIDATION_SPLIT_PATH}")
    required_columns = ["product_name", "brand", TARGET_COLUMN, LABEL_COLUMN]
    header = pd.read_csv(VALIDATION_SPLIT_PATH, nrows=0).columns.tolist()
    missing = [column for column in required_columns if column not in header]
    if missing:
        raise ValueError(f"Validation split is missing columns: {missing}")
    validation_data = pd.read_csv(
        VALIDATION_SPLIT_PATH,
        usecols=required_columns,
        keep_default_na=False,
        low_memory=False,
    )
    csv_labels = validation_data[LABEL_COLUMN].to_numpy(dtype=np.int64)
    if not np.array_equal(csv_labels, validation_labels):
        raise ValueError("Validation CSV labels do not align with validation_labels.npy.")
    expected_categories = np.asarray(
        [label_to_category[int(label)] for label in validation_labels], dtype=np.int64
    )
    csv_categories = validation_data[TARGET_COLUMN].to_numpy(dtype=np.int64)
    if not np.array_equal(csv_categories, expected_categories):
        raise ValueError("Validation category values do not match the label mapping.")
    return validation_data


def candidate_comparison_frame(
    results: list[dict[str, Any]], selected_id: str
) -> pd.DataFrame:
    """Flatten candidate settings and aggregate metrics into a concise table."""

    rows: list[dict[str, Any]] = []
    for result in results:
        parameters = result["parameters"]
        rows.append(
            {
                "candidate_id": result["candidate_id"],
                "model_type": result["model_type"],
                "C": parameters["C"],
                "class_weight": parameters["class_weight"] or "none",
                "solver": parameters.get("solver", "not_applicable"),
                "fit_seconds": result["training"]["fit_seconds"],
                "iterations": ",".join(
                    str(value) for value in result["training"]["iterations"]
                ),
                **result["validation_metrics"],
                "selected": result["candidate_id"] == selected_id,
            }
        )
    frame = pd.DataFrame(rows)
    frame["macro_f1_rank"] = (
        frame["macro_f1"].rank(method="min", ascending=False).astype(int)
    )
    return frame.sort_values(
        ["macro_f1", "weighted_f1", "accuracy"],
        ascending=False,
        ignore_index=True,
    )


def weighting_analysis(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Quantify balanced-minus-unweighted validation trade-offs."""

    pairs: list[dict[str, Any]] = []
    grouped: dict[tuple[str, float], dict[str, dict[str, Any]]] = {}
    for result in results:
        key = (result["model_type"], float(result["parameters"]["C"]))
        weight = result["parameters"]["class_weight"] or "none"
        grouped.setdefault(key, {})[weight] = result

    delta_metrics = (
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_precision",
        "weighted_recall",
        "weighted_f1",
    )
    for (model_type, regularization), group in grouped.items():
        if "none" not in group or "balanced" not in group:
            continue
        unweighted = group["none"]["validation_metrics"]
        balanced = group["balanced"]["validation_metrics"]
        pairs.append(
            {
                "model_type": model_type,
                "C": regularization,
                "balanced_minus_unweighted": {
                    metric: float(balanced[metric] - unweighted[metric])
                    for metric in delta_metrics
                },
                "unweighted_candidate_id": group["none"]["candidate_id"],
                "balanced_candidate_id": group["balanced"]["candidate_id"],
            }
        )
    best_balanced = max(
        (
            result
            for result in results
            if result["parameters"]["class_weight"] == "balanced"
        ),
        key=lambda result: result["validation_metrics"]["macro_f1"],
    )
    best_unweighted = max(
        (
            result
            for result in results
            if result["parameters"]["class_weight"] is None
        ),
        key=lambda result: result["validation_metrics"]["macro_f1"],
    )
    improved_macro_f1_count = sum(
        pair["balanced_minus_unweighted"]["macro_f1"] > 0 for pair in pairs
    )
    return {
        "interpretation": (
            "Positive deltas mean class weighting improved the metric on validation; "
            "negative deltas mean it reduced the metric. No test data was consulted."
        ),
        "observed_trade_off": (
            f"Balanced weighting improved validation Macro F1 in "
            f"{improved_macro_f1_count} of {len(pairs)} matched comparisons. The best "
            f"balanced candidate was {best_balanced['candidate_id']} with Macro F1 "
            f"{best_balanced['validation_metrics']['macro_f1']:.6f}; the best "
            f"unweighted candidate was {best_unweighted['candidate_id']} with Macro "
            f"F1 {best_unweighted['validation_metrics']['macro_f1']:.6f}. The paired "
            "precision, recall, F1, and accuracy deltas below show where weighting "
            "traded minority-oriented recall for precision or overall performance."
        ),
        "paired_validation_differences": pairs,
    }


def combined_candidate_report(results: list[dict[str, Any]]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for result in results:
        for category_row in result["per_category_metrics"]:
            rows.append(
                {
                    "candidate_id": result["candidate_id"],
                    "model_type": result["model_type"],
                    "C": result["parameters"]["C"],
                    "class_weight": result["parameters"]["class_weight"] or "none",
                    **category_row,
                }
            )
    return pd.DataFrame(rows)


def print_header(inputs: dict[str, Any], candidate_count: int) -> None:
    print("Classifier training")
    print("-------------------")
    print()
    print(f"Training rows:     {len(inputs['train_features']):,}")
    print(f"Validation rows:   {len(inputs['validation_features']):,}")
    print(f"Categories:        {len(inputs['label_to_category'])}")
    print(f"Embedding dim:     {inputs['train_features'].shape[1]}")
    print(f"Candidates:        {candidate_count}")
    print("Test set used:     NO")
    print()


def print_summary(
    selected: dict[str, Any],
    logistic_count: int,
    linear_svc_count: int,
) -> None:
    metrics = selected["validation_metrics"]
    print()
    print("Candidates evaluated:")
    print(f"{logistic_count} Logistic Regression configurations")
    print(f"{linear_svc_count} LinearSVC configurations")
    print()
    print("Selected validation model:")
    print(selected["model_type"])
    print()
    print("Parameters:")
    print(f"C = {selected['parameters']['C']}")
    print(f"class_weight = {selected['parameters']['class_weight']}")
    print()
    print("Validation:")
    print(f"Accuracy:     {metrics['accuracy']:.6f}")
    print(f"Macro F1:     {metrics['macro_f1']:.6f}")
    print(f"Weighted F1:  {metrics['weighted_f1']:.6f}")
    print()
    print("Test set used:")
    print("NO")
    print()
    print(f"Saved model: {relative_path(CLASSIFIER_PATH)}")
    print(f"Reports: {relative_path(MODEL_SELECTION_REPORT_DIRECTORY)}/")


def main() -> None:
    """Fit candidates on train, select on validation, and preserve all outputs."""

    inputs = load_and_validate_modeling_inputs()
    configurations = candidate_configurations()
    print_header(inputs, len(configurations))

    train_features = inputs["train_features"]
    train_labels = inputs["train_labels"]
    validation_features = inputs["validation_features"]
    validation_labels = inputs["validation_labels"]
    labels = np.asarray(sorted(inputs["label_to_category"]), dtype=np.int64)

    results: list[dict[str, Any]] = []
    estimators: dict[str, Any] = {}
    for index, configuration in enumerate(configurations, start=1):
        print(
            f"[{index}/{len(configurations)}] {configuration['candidate_id']}... ",
            end="",
            flush=True,
        )
        estimator, training_details = fit_candidate(
            configuration, train_features, train_labels
        )
        predictions = np.asarray(estimator.predict(validation_features), dtype=np.int64)
        aggregate_metrics = validation_metrics(validation_labels, predictions)
        category_metrics = per_category_metrics(
            validation_labels,
            predictions,
            labels,
            inputs["label_to_category"],
        )
        result = {
            **configuration,
            "training": training_details,
            "validation_metrics": aggregate_metrics,
            "per_category_metrics": category_metrics,
        }
        results.append(result)
        estimators[configuration["candidate_id"]] = estimator
        print(
            f"Macro F1={aggregate_metrics['macro_f1']:.6f}, "
            f"accuracy={aggregate_metrics['accuracy']:.6f}, "
            f"fit={training_details['fit_seconds']:.1f}s"
        )

    selected, selection_reason = select_candidate(results)
    selected_estimator = estimators[selected["candidate_id"]]
    selected_predictions = np.asarray(
        selected_estimator.predict(validation_features), dtype=np.int64
    )
    selected_per_category = selected["per_category_metrics"]

    MODEL_SELECTION_REPORT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    validation_data = load_validation_metadata(
        validation_labels, inputs["label_to_category"]
    )

    probability_checks: dict[str, Any] | None = None
    validation_probabilities: np.ndarray | None = None
    if hasattr(selected_estimator, "predict_proba"):
        validation_probabilities, probability_checks = probability_sanity_checks(
            selected_estimator, validation_features, selected_predictions
        )
        np.save(
            VALIDATION_PROBABILITIES_PATH,
            validation_probabilities,
            allow_pickle=False,
        )

    comparison = candidate_comparison_frame(results, selected["candidate_id"])
    comparison.to_csv(MODEL_COMPARISON_PATH, index=False)
    combined_candidate_report(results).to_csv(
        CANDIDATE_CLASSIFICATION_REPORTS_PATH, index=False
    )
    pd.DataFrame(selected_per_category).to_csv(
        VALIDATION_CLASSIFICATION_REPORT_PATH, index=False
    )
    confusion_frame, top_confusions = confusion_outputs(
        validation_labels,
        selected_predictions,
        labels,
        inputs["label_to_category"],
    )
    confusion_frame.to_csv(VALIDATION_CONFUSION_MATRIX_PATH, index=False)
    top_confusions.to_csv(VALIDATION_TOP_CONFUSIONS_PATH, index=False)
    category_performance_frame(selected_per_category, train_labels).to_csv(
        VALIDATION_CATEGORY_PERFORMANCE_PATH, index=False
    )
    predictions_frame = validation_prediction_frame(
        validation_data,
        validation_labels,
        selected_predictions,
        inputs["label_to_category"],
        validation_probabilities,
    )
    predictions_frame.to_csv(VALIDATION_PREDICTIONS_PATH, index=False)

    save_classifier(selected_estimator, CLASSIFIER_PATH)
    reloaded_classifier = load_classifier(CLASSIFIER_PATH)
    reloaded_predictions = np.asarray(
        reloaded_classifier.predict(validation_features), dtype=np.int64
    )
    reload_prediction_match = bool(
        np.array_equal(reloaded_predictions, selected_predictions)
    )
    if not reload_prediction_match:
        raise RuntimeError("Reloaded classifier predictions differ from the saved model.")

    timestamp = datetime.now(timezone.utc).isoformat()
    environment = {
        "scikit_learn_version": importlib_metadata.version("scikit-learn"),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "joblib_version": importlib_metadata.version("joblib"),
    }
    embedding_metadata = inputs["embedding_metadata"]
    selection_document = {
        "creation_timestamp_utc": timestamp,
        "selection_metric": MODEL_SELECTION_METRIC,
        "selection_metric_explanation": (
            "Macro F1 gives equal importance to every category and therefore exposes "
            "poor performance on minority categories that could be hidden by overall "
            "accuracy. Weighted F1 and accuracy are secondary metrics."
        ),
        "selection_policy": {
            "primary_metric": MODEL_SELECTION_METRIC,
            "logistic_regression_near_tie_tolerance": (
                LOGISTIC_REGRESSION_NEAR_TIE_TOLERANCE
            ),
        },
        "candidate_models": results,
        "selected_model": {
            "candidate_id": selected["candidate_id"],
            "model_type": selected["model_type"],
            "parameters": selected["parameters"],
            "validation_metrics": selected["validation_metrics"],
        },
        "selection_reason": selection_reason,
        "class_weighting_analysis": weighting_analysis(results),
        "dataset": {
            "train_rows": int(len(train_features)),
            "validation_rows": int(len(validation_features)),
            "number_of_categories": int(len(labels)),
            "embedding_dimension": int(train_features.shape[1]),
        },
        "probability_checks": probability_checks,
        "reload_check": {"validation_predictions_identical": reload_prediction_match},
        "environment": environment,
        "test_set": {
            "used": False,
            "arrays_loaded": False,
            "labels_used": False,
            "note": "The test set is intentionally untouched during model development.",
        },
    }
    save_json(selection_document, MODEL_SELECTION_PATH)

    classifier_metadata = {
        "creation_timestamp_utc": timestamp,
        "model_type": selected["model_type"],
        "candidate_id": selected["candidate_id"],
        "parameters": selected["parameters"],
        "selection_metric": MODEL_SELECTION_METRIC,
        "validation_metrics": selected["validation_metrics"],
        "embedding_model": embedding_metadata["model_name"],
        "embedding_model_revision": embedding_metadata.get("model_revision"),
        "embedding_dimension": int(embedding_metadata["embedding_dimension"]),
        "embedding_normalized": bool(embedding_metadata["normalized_embeddings"]),
        "label_mapping_path": relative_path(LABEL_MAPPING_PATH),
        "random_seed": RANDOM_SEED,
        "training": {
            "train_rows": int(len(train_features)),
            "validation_rows": int(len(validation_features)),
            "fit_split": "train only",
            "selection_split": "validation only",
        },
        "environment": environment,
        "probability_output": {
            "available": validation_probabilities is not None,
            "validation_probabilities_path": (
                relative_path(VALIDATION_PROBABILITIES_PATH)
                if validation_probabilities is not None
                else None
            ),
            "class_order": (
                probability_checks["class_order"] if probability_checks else None
            ),
        },
        "reload_validation_predictions_identical": reload_prediction_match,
        "test_evaluated": False,
        "transformer_loaded_during_training": False,
        "classifier_artifact_path": relative_path(CLASSIFIER_PATH),
    }
    save_json(classifier_metadata, CLASSIFIER_METADATA_PATH)

    required_outputs = [
        CLASSIFIER_PATH,
        CLASSIFIER_METADATA_PATH,
        MODEL_COMPARISON_PATH,
        MODEL_SELECTION_PATH,
        CANDIDATE_CLASSIFICATION_REPORTS_PATH,
        VALIDATION_CLASSIFICATION_REPORT_PATH,
        VALIDATION_CONFUSION_MATRIX_PATH,
        VALIDATION_TOP_CONFUSIONS_PATH,
        VALIDATION_CATEGORY_PERFORMANCE_PATH,
        VALIDATION_PREDICTIONS_PATH,
    ]
    if validation_probabilities is not None:
        required_outputs.append(VALIDATION_PROBABILITIES_PATH)
    for path in required_outputs:
        require_nonempty_file(path)

    print_summary(
        selected,
        logistic_count=sum(
            result["model_type"] == "LogisticRegression" for result in results
        ),
        linear_svc_count=sum(result["model_type"] == "LinearSVC" for result in results),
    )


if __name__ == "__main__":
    main()
