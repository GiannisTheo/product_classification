"""Multiclass probability calibration diagnostics and temperature scaling."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss


def softmax(scores: np.ndarray) -> np.ndarray:
    """Convert a two-dimensional score matrix to stable class probabilities."""

    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError(f"Class scores must be a matrix; got shape {values.shape}.")
    shifted = values - values.max(axis=1, keepdims=True)
    exponentiated = np.exp(shifted)
    return exponentiated / exponentiated.sum(axis=1, keepdims=True)


def apply_temperature(scores: np.ndarray, temperature: float) -> np.ndarray:
    """Apply one positive temperature to multiclass logits."""

    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be a finite positive number.")
    return softmax(np.asarray(scores, dtype=np.float64) / temperature)


def apply_saved_calibration(
    classifier: Any,
    features: np.ndarray,
    raw_probabilities: np.ndarray,
    artifact: dict[str, Any],
) -> np.ndarray:
    """Apply exactly the persisted calibration decision used during evaluation."""

    raw = np.asarray(raw_probabilities, dtype=np.float64)
    if raw.ndim != 2:
        raise ValueError("Raw classifier probabilities must be a matrix.")
    if not artifact.get("applied"):
        if artifact.get("method") != "none_native_predict_proba":
            raise ValueError("Unsupported persisted no-calibration method.")
        if not np.isclose(float(artifact.get("temperature", 1.0)), 1.0):
            raise ValueError("A no-calibration artifact must use temperature 1.0.")
        return raw

    if artifact.get("method") != "temperature_scaling":
        raise ValueError(f"Unsupported calibration method: {artifact.get('method')!r}")
    if not hasattr(classifier, "decision_function"):
        raise TypeError("Temperature scaling requires classifier decision logits.")
    scores = np.asarray(classifier.decision_function(features), dtype=np.float64)
    if scores.shape != raw.shape:
        raise ValueError("Classifier logits and raw probabilities differ in shape.")
    return apply_temperature(scores, float(artifact["temperature"]))


def _temperature_nll(
    log_temperature: float,
    scores: np.ndarray,
    true_class_indices: np.ndarray,
) -> float:
    temperature = float(np.exp(log_temperature))
    scaled = np.asarray(scores, dtype=np.float64) / temperature
    maxima = scaled.max(axis=1)
    log_normalizers = maxima + np.log(
        np.exp(scaled - maxima[:, None]).sum(axis=1)
    )
    true_scores = scaled[np.arange(len(scaled)), true_class_indices]
    return float(np.mean(log_normalizers - true_scores))


def fit_temperature(
    scores: np.ndarray,
    true_labels: np.ndarray,
    class_order: np.ndarray,
    lower: float = 0.2,
    upper: float = 5.0,
    iterations: int = 80,
) -> dict[str, Any]:
    """Fit a scalar temperature by deterministic bounded NLL minimization."""

    values = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(true_labels, dtype=np.int64)
    classes = np.asarray(class_order, dtype=np.int64)
    if values.shape != (len(labels), len(classes)):
        raise ValueError("Calibration scores, labels, and class order are inconsistent.")
    class_to_index = {int(label): index for index, label in enumerate(classes)}
    try:
        true_indices = np.asarray(
            [class_to_index[int(label)] for label in labels], dtype=np.int64
        )
    except KeyError as error:
        raise ValueError(f"Calibration label is absent from model classes: {error}")

    # Golden-section search is sufficient for this smooth one-dimensional objective
    # and avoids adding an optimization dependency solely for temperature scaling.
    left = float(np.log(lower))
    right = float(np.log(upper))
    ratio = (np.sqrt(5.0) - 1.0) / 2.0
    inner_left = right - ratio * (right - left)
    inner_right = left + ratio * (right - left)
    loss_left = _temperature_nll(inner_left, values, true_indices)
    loss_right = _temperature_nll(inner_right, values, true_indices)
    for _ in range(iterations):
        if loss_left <= loss_right:
            right = inner_right
            inner_right = inner_left
            loss_right = loss_left
            inner_left = right - ratio * (right - left)
            loss_left = _temperature_nll(inner_left, values, true_indices)
        else:
            left = inner_left
            inner_left = inner_right
            loss_left = loss_right
            inner_right = left + ratio * (right - left)
            loss_right = _temperature_nll(inner_right, values, true_indices)

    temperature = float(np.exp((left + right) / 2.0))
    return {
        "temperature": temperature,
        "calibration_nll_before": _temperature_nll(0.0, values, true_indices),
        "calibration_nll_after": _temperature_nll(
            float(np.log(temperature)), values, true_indices
        ),
        "optimization": {
            "method": "bounded_golden_section_search_on_log_temperature",
            "temperature_bounds": [float(lower), float(upper)],
            "iterations": int(iterations),
        },
    }


def multiclass_brier_score(
    true_labels: np.ndarray,
    probabilities: np.ndarray,
    class_order: np.ndarray,
) -> float:
    """Return mean summed squared error against one-hot class outcomes."""

    labels = np.asarray(true_labels, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    classes = np.asarray(class_order, dtype=np.int64)
    class_to_index = {int(label): index for index, label in enumerate(classes)}
    targets = np.zeros_like(probabilities)
    targets[
        np.arange(len(labels)),
        np.asarray([class_to_index[int(label)] for label in labels]),
    ] = 1.0
    return float(np.mean(np.sum((probabilities - targets) ** 2, axis=1)))


def calibration_table(
    true_labels: np.ndarray,
    probabilities: np.ndarray,
    class_order: np.ndarray,
    bins: int = 10,
) -> pd.DataFrame:
    """Summarize confidence, empirical accuracy, and gap in fixed-width bins."""

    labels = np.asarray(true_labels, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    classes = np.asarray(class_order, dtype=np.int64)
    predictions = classes[np.argmax(probabilities, axis=1)]
    confidence = probabilities.max(axis=1)
    edges = np.linspace(0.0, 1.0, bins + 1)
    rows: list[dict[str, Any]] = []
    for index in range(bins):
        lower = float(edges[index])
        upper = float(edges[index + 1])
        if index == bins - 1:
            mask = (confidence >= lower) & (confidence <= upper)
        else:
            mask = (confidence >= lower) & (confidence < upper)
        count = int(mask.sum())
        mean_confidence = float(confidence[mask].mean()) if count else None
        empirical_accuracy = (
            float(np.mean(predictions[mask] == labels[mask])) if count else None
        )
        rows.append(
            {
                "bin_index": index,
                "bin_lower": lower,
                "bin_upper": upper,
                "confidence_bin": f"{lower:.1f}-{upper:.1f}",
                "count": count,
                "fraction": float(count / len(labels)),
                "mean_confidence": mean_confidence,
                "empirical_accuracy": empirical_accuracy,
                "calibration_gap": (
                    float(empirical_accuracy - mean_confidence)
                    if count
                    else None
                ),
            }
        )
    return pd.DataFrame(rows)


def calibration_metrics(
    true_labels: np.ndarray,
    probabilities: np.ndarray,
    class_order: np.ndarray,
    bins: int = 10,
) -> dict[str, float]:
    """Calculate NLL, multiclass Brier error, and top-label ECE."""

    table = calibration_table(true_labels, probabilities, class_order, bins=bins)
    populated = table[table["count"] > 0]
    ece = float(
        np.sum(
            populated["fraction"].to_numpy()
            * np.abs(populated["calibration_gap"].to_numpy())
        )
    )
    return {
        "negative_log_loss": float(
            log_loss(true_labels, probabilities, labels=np.asarray(class_order))
        ),
        "multiclass_brier_score": multiclass_brier_score(
            true_labels, probabilities, class_order
        ),
        "expected_calibration_error": ece,
        "number_of_bins": int(bins),
    }


def choose_calibration(
    raw_metrics: dict[str, float],
    scaled_metrics: dict[str, float],
    fitted_temperature: float,
) -> dict[str, Any]:
    """Use scaling only when held-out validation shows meaningful miscalibration."""

    raw_ece = raw_metrics["expected_calibration_error"]
    ece_reduction = raw_ece - scaled_metrics["expected_calibration_error"]
    nll_change = (
        scaled_metrics["negative_log_loss"] - raw_metrics["negative_log_loss"]
    )
    brier_change = (
        scaled_metrics["multiclass_brier_score"]
        - raw_metrics["multiclass_brier_score"]
    )
    meaningfully_miscalibrated = raw_ece >= 0.02
    meaningful_improvement = (
        ece_reduction >= 0.002 and nll_change <= 0.0001 and brier_change <= 0.0001
    )
    apply = bool(meaningfully_miscalibrated and meaningful_improvement)
    if apply:
        reason = (
            "Temperature scaling was retained because the raw held-out validation "
            "ECE was at least 0.02 and scaling reduced ECE by at least 0.002 without "
            "meaningfully worsening NLL or multiclass Brier error."
        )
    elif not meaningfully_miscalibrated:
        reason = (
            "Native probabilities were retained because held-out validation ECE "
            "was below 0.02; the model was not meaningfully miscalibrated."
        )
    else:
        reason = (
            "Native probabilities were retained because fitted temperature scaling "
            "did not improve held-out ECE by at least 0.002 without worsening another "
            "proper scoring rule."
        )
    return {
        "applied": apply,
        "method": "temperature_scaling" if apply else "none_native_predict_proba",
        "temperature": float(fitted_temperature if apply else 1.0),
        "fitted_temperature_considered": float(fitted_temperature),
        "meaningfully_miscalibrated": meaningfully_miscalibrated,
        "meaningful_improvement": meaningful_improvement,
        "ece_reduction": float(ece_reduction),
        "negative_log_loss_change": float(nll_change),
        "multiclass_brier_score_change": float(brier_change),
        "decision_reason": reason,
        "decision_criteria": {
            "minimum_raw_ece": 0.02,
            "minimum_ece_reduction": 0.002,
            "maximum_nll_increase": 0.0001,
            "maximum_brier_increase": 0.0001,
        },
    }
