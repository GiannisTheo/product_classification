"""Confidence diagnostics and validation-only selective-classification policy."""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np
import pandas as pd

from product_classifier.modeling.evaluation import validation_metrics


def probability_diagnostics(
    probabilities: np.ndarray,
    class_order: np.ndarray,
) -> dict[str, np.ndarray]:
    """Derive predictions, top probabilities, margins, and predictive entropy."""

    values = np.asarray(probabilities, dtype=np.float64)
    classes = np.asarray(class_order, dtype=np.int64)
    if values.ndim != 2 or values.shape[1] != len(classes):
        raise ValueError("Probability matrix and model class order are inconsistent.")
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Probabilities must be finite and non-negative.")
    if not np.allclose(values.sum(axis=1), 1.0, rtol=1e-7, atol=1e-7):
        raise ValueError("Probability rows do not sum to one.")

    order = np.argsort(values, axis=1)
    row_indices = np.arange(len(values))
    top_indices = order[:, -1]
    second_indices = order[:, -2]
    top_probabilities = values[row_indices, top_indices]
    second_probabilities = values[row_indices, second_indices]
    clipped = np.clip(values, np.finfo(np.float64).tiny, 1.0)
    return {
        "predicted_labels": classes[top_indices],
        "second_labels": classes[second_indices],
        "top_probability": top_probabilities,
        "second_probability": second_probabilities,
        "probability_margin": top_probabilities - second_probabilities,
        "prediction_entropy": -np.sum(values * np.log(clipped), axis=1),
    }


def threshold_analysis(
    true_labels: np.ndarray,
    probabilities: np.ndarray,
    class_order: np.ndarray,
    thresholds: Iterable[float],
) -> pd.DataFrame:
    """Evaluate coverage and accepted-prediction performance across thresholds."""

    labels = np.asarray(true_labels, dtype=np.int64)
    diagnostics = probability_diagnostics(probabilities, class_order)
    predictions = diagnostics["predicted_labels"]
    confidence = diagnostics["top_probability"]
    expected_labels = np.asarray(class_order, dtype=np.int64)
    rows: list[dict[str, Any]] = []
    for value in thresholds:
        threshold = float(value)
        accepted = confidence >= threshold
        accepted_count = int(accepted.sum())
        rejected_count = int(len(labels) - accepted_count)
        if accepted_count:
            metrics = validation_metrics(labels[accepted], predictions[accepted])
            accepted_accuracy = metrics["accuracy"]
            accepted_macro_f1 = metrics["macro_f1"]
            incorrect = int(np.sum(predictions[accepted] != labels[accepted]))
        else:
            accepted_accuracy = None
            accepted_macro_f1 = None
            incorrect = 0
        rows.append(
            {
                "confidence_threshold": threshold,
                "coverage": float(accepted_count / len(labels)),
                "abstention_rate": float(rejected_count / len(labels)),
                "accepted_accuracy": accepted_accuracy,
                "accepted_macro_f1": accepted_macro_f1,
                "accepted_products": accepted_count,
                "manual_review_products": rejected_count,
                "incorrect_auto_assignments": incorrect,
                "expected_category_count": int(len(expected_labels)),
            }
        )
    return pd.DataFrame(rows)


def select_confidence_threshold(
    analysis: pd.DataFrame,
    target_accuracy: float,
    minimum_coverage: float,
) -> dict[str, Any]:
    """Choose the lowest validation threshold meeting a reliability operating point."""

    eligible = analysis[
        (analysis["accepted_accuracy"] >= target_accuracy)
        & (analysis["coverage"] >= minimum_coverage)
    ]
    if not eligible.empty:
        selected = eligible.sort_values("confidence_threshold").iloc[0]
        criterion = (
            "lowest threshold reaching the validation-derived accepted-accuracy "
            "target while retaining minimum useful coverage"
        )
        target_met = True
    else:
        meaningful = analysis[analysis["coverage"] >= minimum_coverage]
        if meaningful.empty:
            meaningful = analysis[analysis["accepted_products"] > 0]
        selected = meaningful.sort_values(
            ["accepted_accuracy", "coverage", "confidence_threshold"],
            ascending=[False, False, True],
        ).iloc[0]
        criterion = (
            "best observed accepted accuracy among thresholds retaining meaningful "
            "coverage because no candidate reached the operating target"
        )
        target_met = False
    return {
        "confidence_threshold": float(selected["confidence_threshold"]),
        "coverage": float(selected["coverage"]),
        "abstention_rate": float(selected["abstention_rate"]),
        "accepted_accuracy": float(selected["accepted_accuracy"]),
        "accepted_macro_f1": float(selected["accepted_macro_f1"]),
        "accepted_products": int(selected["accepted_products"]),
        "manual_review_products": int(selected["manual_review_products"]),
        "incorrect_auto_assignments": int(
            selected["incorrect_auto_assignments"]
        ),
        "target_accepted_accuracy": float(target_accuracy),
        "minimum_meaningful_coverage": float(minimum_coverage),
        "target_met": target_met,
        "selection_criterion": criterion,
    }


def margin_analysis(
    true_labels: np.ndarray,
    probabilities: np.ndarray,
    class_order: np.ndarray,
    confidence_threshold: float,
    margin_thresholds: Iterable[float],
) -> pd.DataFrame:
    """Measure whether a top-two margin constraint improves the confidence rule."""

    labels = np.asarray(true_labels, dtype=np.int64)
    diagnostics = probability_diagnostics(probabilities, class_order)
    predictions = diagnostics["predicted_labels"]
    confidence = diagnostics["top_probability"]
    margins = diagnostics["probability_margin"]
    rows: list[dict[str, Any]] = []
    for value in margin_thresholds:
        threshold = float(value)
        accepted = (confidence >= confidence_threshold) & (margins >= threshold)
        count = int(accepted.sum())
        if count:
            correct = predictions[accepted] == labels[accepted]
            metrics = validation_metrics(labels[accepted], predictions[accepted])
            accuracy = float(correct.mean())
            macro_f1 = metrics["macro_f1"]
            errors = int((~correct).sum())
        else:
            accuracy = None
            macro_f1 = None
            errors = 0
        rows.append(
            {
                "confidence_threshold": float(confidence_threshold),
                "margin_threshold": threshold,
                "coverage": float(count / len(labels)),
                "abstention_rate": float(1.0 - count / len(labels)),
                "accepted_accuracy": accuracy,
                "accepted_macro_f1": macro_f1,
                "accepted_products": count,
                "manual_review_products": int(len(labels) - count),
                "incorrect_auto_assignments": errors,
            }
        )
    return pd.DataFrame(rows)


def select_margin_policy(
    analysis: pd.DataFrame,
    probability_only_policy: dict[str, Any],
) -> dict[str, Any]:
    """Enable a margin only for a material gain with little coverage loss."""

    baseline_accuracy = float(probability_only_policy["accepted_accuracy"])
    baseline_coverage = float(probability_only_policy["coverage"])
    baseline_errors = int(probability_only_policy["incorrect_auto_assignments"])
    candidates = analysis[
        (analysis["margin_threshold"] > 0)
        & (analysis["coverage"] >= baseline_coverage - 0.05)
        & (analysis["accepted_accuracy"] >= baseline_accuracy + 0.002)
        & (analysis["incorrect_auto_assignments"] < baseline_errors)
    ]
    if candidates.empty:
        return {
            "use_margin_threshold": False,
            "margin_threshold": None,
            "decision_reason": (
                "No margin threshold improved accepted accuracy by at least 0.2 "
                "percentage points while limiting coverage loss to 5 percentage "
                "points, so the simpler probability-only rule was retained."
            ),
            "minimum_accuracy_improvement": 0.002,
            "maximum_coverage_loss": 0.05,
        }

    selected = candidates.sort_values(
        ["margin_threshold", "coverage"], ascending=[True, False]
    ).iloc[0]
    return {
        "use_margin_threshold": True,
        "margin_threshold": float(selected["margin_threshold"]),
        "decision_reason": (
            "The lowest qualifying validation margin improved accepted accuracy by "
            "at least 0.2 percentage points with no more than 5 percentage points "
            "of coverage loss."
        ),
        "minimum_accuracy_improvement": 0.002,
        "maximum_coverage_loss": 0.05,
        "validation_with_margin": {
            "coverage": float(selected["coverage"]),
            "accepted_accuracy": float(selected["accepted_accuracy"]),
            "incorrect_auto_assignments": int(
                selected["incorrect_auto_assignments"]
            ),
        },
    }


def apply_decision_policy(
    probabilities: np.ndarray,
    class_order: np.ndarray,
    policy: dict[str, Any],
) -> np.ndarray:
    """Return the fixed AUTO_ACCEPT/MANUAL_REVIEW decision for each row."""

    diagnostics = probability_diagnostics(probabilities, class_order)
    accepted = diagnostics["top_probability"] >= float(
        policy["confidence_threshold"]
    )
    if policy.get("use_margin_threshold"):
        accepted &= diagnostics["probability_margin"] >= float(
            policy["margin_threshold"]
        )
    return np.where(accepted, "AUTO_ACCEPT", "MANUAL_REVIEW")


def safeguard_metrics(
    true_labels: np.ndarray,
    predicted_labels: np.ndarray,
    decisions: np.ndarray,
) -> dict[str, Any]:
    """Summarize the fixed safeguard on any labeled evaluation split."""

    labels = np.asarray(true_labels, dtype=np.int64)
    predictions = np.asarray(predicted_labels, dtype=np.int64)
    accepted = np.asarray(decisions) == "AUTO_ACCEPT"
    rejected = ~accepted
    accepted_count = int(accepted.sum())
    rejected_count = int(rejected.sum())
    accepted_correct = predictions[accepted] == labels[accepted]
    rejected_correct = predictions[rejected] == labels[rejected]
    return {
        "total_products": int(len(labels)),
        "automatically_accepted_products": accepted_count,
        "manual_review_products": rejected_count,
        "coverage": float(accepted_count / len(labels)),
        "abstention_rate": float(rejected_count / len(labels)),
        "accepted_accuracy": (
            float(accepted_correct.mean()) if accepted_count else None
        ),
        "incorrect_auto_assignments": int((~accepted_correct).sum()),
        "accepted_error_rate": (
            float((~accepted_correct).mean()) if accepted_count else None
        ),
        "rejected_accuracy": (
            float(rejected_correct.mean()) if rejected_count else None
        ),
        "rejected_error_rate": (
            float((~rejected_correct).mean()) if rejected_count else None
        ),
        "rejected_incorrect_predictions": int((~rejected_correct).sum()),
    }
