"""Validation metrics, model selection, and human-readable report construction."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from product_classifier.config import LOGISTIC_REGRESSION_NEAR_TIE_TOLERANCE


def validation_metrics(true_labels: np.ndarray, predictions: np.ndarray) -> dict[str, float]:
    """Calculate aggregate validation metrics with Macro F1 as the primary metric."""

    macro = precision_recall_fscore_support(
        true_labels, predictions, average="macro", zero_division=0
    )
    weighted = precision_recall_fscore_support(
        true_labels, predictions, average="weighted", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(true_labels, predictions)),
        "macro_precision": float(macro[0]),
        "macro_recall": float(macro[1]),
        "macro_f1": float(macro[2]),
        "weighted_precision": float(weighted[0]),
        "weighted_recall": float(weighted[1]),
        "weighted_f1": float(weighted[2]),
    }


def per_category_metrics(
    true_labels: np.ndarray,
    predictions: np.ndarray,
    labels: np.ndarray,
    label_to_category: dict[int, int],
) -> list[dict[str, Any]]:
    """Calculate precision, recall, F1, and support for every original category."""

    precision, recall, f1, support = precision_recall_fscore_support(
        true_labels,
        predictions,
        labels=labels,
        average=None,
        zero_division=0,
    )
    return [
        {
            "label": int(label),
            "category": int(label_to_category[int(label)]),
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
        }
        for index, label in enumerate(labels)
    ]


def select_candidate(
    candidate_results: list[dict[str, Any]],
) -> tuple[dict[str, Any], str]:
    """Select by Macro F1, preserving probability support for a near tie."""

    if not candidate_results:
        raise ValueError("No candidate results are available for model selection.")
    best_overall = max(
        candidate_results, key=lambda result: result["validation_metrics"]["macro_f1"]
    )
    logistic_results = [
        result
        for result in candidate_results
        if result["model_type"] == "LogisticRegression"
    ]
    best_logistic = max(
        logistic_results, key=lambda result: result["validation_metrics"]["macro_f1"]
    )

    if best_overall["model_type"] == "LinearSVC":
        advantage = (
            best_overall["validation_metrics"]["macro_f1"]
            - best_logistic["validation_metrics"]["macro_f1"]
        )
        if advantage <= LOGISTIC_REGRESSION_NEAR_TIE_TOLERANCE:
            return best_logistic, (
                "LinearSVC's best validation Macro F1 exceeds the best Logistic "
                f"Regression result by only {advantage:.6f}, within the predefined "
                f"near-tie tolerance of {LOGISTIC_REGRESSION_NEAR_TIE_TOLERANCE:.3f}. "
                "Logistic Regression was selected because it provides predict_proba "
                "for the next-stage calibration and confidence analysis."
            )
        return best_overall, (
            "LinearSVC was selected because its validation Macro F1 exceeded the best "
            f"Logistic Regression result by {advantage:.6f}, greater than the "
            f"predefined near-tie tolerance of "
            f"{LOGISTIC_REGRESSION_NEAR_TIE_TOLERANCE:.3f}."
        )

    return best_overall, (
        "Logistic Regression achieved the highest validation Macro F1 and also "
        "provides class probabilities needed for later calibration and confidence "
        "analysis."
    )


def probability_sanity_checks(
    estimator: Any,
    validation_features: np.ndarray,
    predictions: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Validate Logistic Regression probabilities without selecting thresholds."""

    probabilities = np.asarray(estimator.predict_proba(validation_features))
    expected_shape = (len(validation_features), len(estimator.classes_))
    finite = bool(np.isfinite(probabilities).all())
    row_sums = probabilities.sum(axis=1)
    rows_sum_to_one = bool(np.allclose(row_sums, 1.0, rtol=1e-7, atol=1e-7))
    probability_predictions = np.asarray(estimator.classes_)[
        np.argmax(probabilities, axis=1)
    ]
    predictions_match = bool(np.array_equal(probability_predictions, predictions))
    shape_correct = probabilities.shape == expected_shape
    if not (shape_correct and finite and rows_sum_to_one and predictions_match):
        raise RuntimeError("Selected Logistic Regression probability checks failed.")
    return probabilities, {
        "shape": [int(value) for value in probabilities.shape],
        "shape_correct": shape_correct,
        "nan_count": int(np.isnan(probabilities).sum()),
        "infinite_count": int(np.isinf(probabilities).sum()),
        "rows_sum_to_one": rows_sum_to_one,
        "minimum_row_sum": float(row_sums.min()),
        "maximum_row_sum": float(row_sums.max()),
        "argmax_matches_predict": predictions_match,
        "class_order": [int(value) for value in estimator.classes_],
    }


def confusion_outputs(
    true_labels: np.ndarray,
    predictions: np.ndarray,
    labels: np.ndarray,
    label_to_category: dict[int, int],
    top_n: int = 20,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create a structured confusion matrix and ranked off-diagonal pairs."""

    matrix = confusion_matrix(true_labels, predictions, labels=labels)
    matrix_frame = pd.DataFrame(
        matrix,
        columns=[f"predicted_category_{label_to_category[int(label)]}" for label in labels],
    )
    matrix_frame.insert(
        0, "true_category", [label_to_category[int(label)] for label in labels]
    )
    matrix_frame.insert(0, "true_label", labels.astype(int))

    rows: list[dict[str, Any]] = []
    for true_index, true_label in enumerate(labels):
        true_support = int(matrix[true_index].sum())
        for predicted_index, predicted_label in enumerate(labels):
            count = int(matrix[true_index, predicted_index])
            if true_index == predicted_index or count == 0:
                continue
            rows.append(
                {
                    "true_label": int(true_label),
                    "true_category": int(label_to_category[int(true_label)]),
                    "predicted_label": int(predicted_label),
                    "predicted_category": int(
                        label_to_category[int(predicted_label)]
                    ),
                    "count": count,
                    "percentage_of_true_category": float(
                        100.0 * count / true_support
                    ),
                }
            )
    top_confusions = pd.DataFrame(rows).sort_values(
        ["count", "true_category", "predicted_category"],
        ascending=[False, True, True],
        ignore_index=True,
    )
    return matrix_frame, top_confusions.head(top_n).copy()


def validation_prediction_frame(
    validation_data: pd.DataFrame,
    true_labels: np.ndarray,
    predictions: np.ndarray,
    label_to_category: dict[int, int],
    probabilities: np.ndarray | None,
) -> pd.DataFrame:
    """Combine validation predictions with ordered product metadata."""

    if len(validation_data) != len(true_labels):
        raise ValueError("Validation CSV and validation labels have different row counts.")
    output = pd.DataFrame(
        {
            "validation_row_index": np.arange(len(validation_data), dtype=np.int64),
            "product_name": validation_data["product_name"],
            "brand": validation_data["brand"],
            "true_category": [label_to_category[int(label)] for label in true_labels],
            "true_label": true_labels,
            "predicted_category": [
                label_to_category[int(label)] for label in predictions
            ],
            "predicted_label": predictions,
            "is_correct": true_labels == predictions,
        }
    )
    if probabilities is not None:
        ordered = np.sort(probabilities, axis=1)
        top_1 = ordered[:, -1]
        top_2 = ordered[:, -2]
        output["maximum_predicted_probability"] = top_1
        output["second_highest_probability"] = top_2
        output["top_1_minus_top_2_margin"] = top_1 - top_2
    return output


def category_performance_frame(
    selected_per_category: list[dict[str, Any]],
    train_labels: np.ndarray,
) -> pd.DataFrame:
    """Relate category validation performance to training and validation support."""

    train_values, train_counts = np.unique(train_labels, return_counts=True)
    train_support = {
        int(label): int(count) for label, count in zip(train_values, train_counts)
    }
    rows = [
        {
            "label": row["label"],
            "category": row["category"],
            "train_support": train_support[row["label"]],
            "validation_support": row["support"],
            "precision": row["precision"],
            "recall": row["recall"],
            "f1": row["f1"],
        }
        for row in selected_per_category
    ]
    return pd.DataFrame(rows).sort_values(
        ["train_support", "category"], ignore_index=True
    )
