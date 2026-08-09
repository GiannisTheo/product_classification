"""Analytical figures and Markdown reporting for final model evaluation."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

MATPLOTLIB_CACHE_DIRECTORY = Path("/tmp/product_classifier_matplotlib")
MATPLOTLIB_CACHE_DIRECTORY.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MATPLOTLIB_CACHE_DIRECTORY))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _save_figure(figure: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def create_evaluation_figures(
    figure_directory: Path,
    calibration: pd.DataFrame,
    thresholds: pd.DataFrame,
    category_performance: pd.DataFrame,
    normalized_confusion: pd.DataFrame,
    predictions: pd.DataFrame,
) -> list[Path]:
    """Create the six decision-relevant figures used in the report."""

    figure_directory.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    figure, axis = plt.subplots(figsize=(6.5, 5.5))
    axis.plot([0, 1], [0, 1], linestyle="--", color="0.5", label="Perfect calibration")
    for source, group in calibration.groupby("probability_source"):
        populated = group[group["count"] > 0]
        axis.plot(
            populated["mean_confidence"],
            populated["empirical_accuracy"],
            marker="o",
            linewidth=1.8,
            label=source.replace("_", " ").title(),
        )
    axis.set(xlabel="Mean predicted confidence", ylabel="Empirical accuracy")
    axis.set_title("Validation reliability (held-out threshold subset)")
    axis.set_xlim(0, 1.01)
    axis.set_ylim(0, 1.01)
    axis.grid(alpha=0.25)
    axis.legend()
    path = figure_directory / "validation_reliability.png"
    _save_figure(figure, path)
    paths.append(path)

    figure, axis = plt.subplots(figsize=(7, 4.5))
    axis.plot(
        thresholds["confidence_threshold"],
        100 * thresholds["coverage"],
        color="#2b6cb0",
        linewidth=2,
    )
    axis.set(
        xlabel="Confidence threshold",
        ylabel="Coverage (%)",
        title="Validation confidence threshold vs automation coverage",
    )
    axis.set_ylim(0, 101)
    axis.grid(alpha=0.25)
    path = figure_directory / "threshold_vs_coverage.png"
    _save_figure(figure, path)
    paths.append(path)

    figure, axis = plt.subplots(figsize=(7, 4.5))
    populated = thresholds[thresholds["accepted_accuracy"].notna()]
    axis.plot(
        populated["confidence_threshold"],
        100 * populated["accepted_accuracy"],
        color="#2f855a",
        linewidth=2,
    )
    axis.set(
        xlabel="Confidence threshold",
        ylabel="Accepted-prediction accuracy (%)",
        title="Validation threshold vs accepted-prediction accuracy",
    )
    axis.grid(alpha=0.25)
    path = figure_directory / "threshold_vs_accepted_accuracy.png"
    _save_figure(figure, path)
    paths.append(path)

    figure, axis = plt.subplots(figsize=(7, 5))
    axis.scatter(
        category_performance["training_support"],
        category_performance["f1"],
        s=55,
        color="#805ad5",
        alpha=0.85,
    )
    for row in category_performance.itertuples():
        axis.annotate(
            str(int(row.category)),
            (row.training_support, row.f1),
            xytext=(4, 3),
            textcoords="offset points",
            fontsize=8,
        )
    axis.set_xscale("log")
    axis.set(
        xlabel="Training category support (log scale)",
        ylabel="Test F1",
        title="Training support vs final test category F1",
    )
    minimum_f1 = float(category_performance["f1"].min())
    axis.set_ylim(max(0.0, minimum_f1 - 0.04), 1.005)
    axis.grid(alpha=0.25)
    path = figure_directory / "training_support_vs_test_f1.png"
    _save_figure(figure, path)
    paths.append(path)

    values = normalized_confusion.drop(columns=["true_label", "true_category"]).to_numpy()
    category_labels = normalized_confusion["true_category"].astype(str).tolist()
    figure, axis = plt.subplots(figsize=(8, 7))
    image = axis.imshow(values, interpolation="nearest", cmap="Blues", vmin=0, vmax=1)
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04, label="Row-normalized rate")
    axis.set_xticks(np.arange(len(category_labels)), labels=category_labels, rotation=45, ha="right")
    axis.set_yticks(np.arange(len(category_labels)), labels=category_labels)
    axis.set(xlabel="Predicted category", ylabel="True category", title="Normalized final test confusion matrix")
    path = figure_directory / "test_confusion_matrix_normalized.png"
    _save_figure(figure, path)
    paths.append(path)

    figure, axis = plt.subplots(figsize=(7, 4.5))
    correct = predictions.loc[predictions["correct"], "top_probability"]
    incorrect = predictions.loc[~predictions["correct"], "top_probability"]
    bins = np.linspace(0, 1, 31)
    axis.hist(correct, bins=bins, density=True, alpha=0.60, label="Correct")
    axis.hist(incorrect, bins=bins, density=True, alpha=0.70, label="Incorrect")
    axis.set(
        xlabel="Top predicted probability",
        ylabel="Density",
        title="Test confidence distribution: correct vs incorrect",
    )
    axis.legend()
    axis.grid(alpha=0.2)
    path = figure_directory / "confidence_correct_vs_incorrect.png"
    _save_figure(figure, path)
    paths.append(path)

    return paths


def _percentage(value: float | None) -> str:
    return "n/a" if value is None else f"{100.0 * value:.2f}%"


def _category_table(frame: pd.DataFrame) -> str:
    lines = [
        "| Category | Train support | Test support | Precision | Recall | F1 | Errors |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in frame.sort_values("category").itertuples():
        lines.append(
            f"| {int(row.category)} | {int(row.training_support):,} | "
            f"{int(row.test_support):,} | {row.precision:.4f} | {row.recall:.4f} | "
            f"{row.f1:.4f} | {int(row.error_count)} |"
        )
    return "\n".join(lines)


def _failure_mode_section(mode: dict[str, Any]) -> str:
    examples = mode.get("representative_products", [])
    example_text = "; ".join(f"`{value}`" for value in examples) or "None available"
    evidence_parts = [f"{mode['affected_test_examples']} affected test errors"]
    if mode.get("percentage_of_all_errors") is not None:
        evidence_parts.append(
            f"{mode['percentage_of_all_errors']:.2f}% of all test errors"
        )
    if mode.get("average_confidence") is not None:
        evidence_parts.append(
            f"mean confidence {mode['average_confidence']:.4f}"
        )
    if mode.get("test_f1") is not None:
        evidence_parts.append(f"category F1 {mode['test_f1']:.4f}")
    if mode.get("error_rate_ratio") is not None:
        evidence_parts.append(
            f"error-rate ratio vs comparison group {mode['error_rate_ratio']:.2f}x"
        )
    evidence_summary = mode.get("evidence_summary", "").strip()
    if evidence_summary:
        evidence_summary = evidence_summary.rstrip(".") + ". "
    return (
        f"### Failure Mode {mode['rank']}: {mode['failure_mode']}\n\n"
        f"**Evidence.** {', '.join(evidence_parts)}. {evidence_summary}"
        f"Representative products: "
        f"{example_text}.\n\n"
        f"**Likely cause.** {mode['likely_cause']}\n\n"
        f"**Proposed improvement.** {mode['proposed_improvement']}"
    )


def build_analysis_report(
    model: dict[str, Any],
    test_metrics: dict[str, float],
    category_performance: pd.DataFrame,
    calibration: dict[str, Any],
    policy: dict[str, Any],
    validation_safeguard: dict[str, Any],
    test_safeguard: dict[str, Any],
    top_confusions: pd.DataFrame,
    failure_modes: list[dict[str, Any]],
    support_relationship: dict[str, Any],
    high_confidence_errors: pd.DataFrame,
    dataset: dict[str, Any],
) -> str:
    """Build the concise assignment-ready final analytical report."""

    raw = calibration["selection_subset_metrics"]["raw"]
    scaled = calibration["selection_subset_metrics"]["temperature_scaled"]
    calibration_decision = calibration["decision"]
    confusion_lines = []
    for row in top_confusions.head(5).itertuples():
        confusion_lines.append(
            f"- Category {int(row.true_category)} → {int(row.predicted_category)}: "
            f"{int(row.count)} errors ({row.percentage_of_errors:.2f}% of errors), "
            f"mean confidence {row.average_confidence:.4f}."
        )
    failure_sections = "\n\n".join(
        _failure_mode_section(mode) for mode in failure_modes
    )
    high_confidence_count = len(high_confidence_errors)
    maximum_error_confidence = (
        float(high_confidence_errors["top_probability"].max())
        if high_confidence_count
        else None
    )
    probability_point = policy["validation_probability_only_operating_point"]
    if policy["use_margin_threshold"]:
        margin_tradeoff = (
            f"Adding the validation-supported {policy['margin_threshold']:.2f} margin "
            f"reduced that to {validation_safeguard['incorrect_auto_assignments']} "
            f"errors and raised accepted accuracy to "
            f"{validation_safeguard['accepted_accuracy'] * 100:.2f}%, at "
            f"{validation_safeguard['coverage'] * 100:.2f}% coverage."
        )
    else:
        margin_tradeoff = (
            "No candidate margin produced a material validation improvement, so the "
            "simpler probability-only rule was retained."
        )

    return f"""# Model Evaluation and Error Analysis

## 1. Evaluation Setup

The final artifact is `{model['model_type']}` with parameters `{model['parameters']}`. It consumes {dataset['embedding_dimension']}-dimensional frozen `{model['embedding_model']}` embeddings for {dataset['number_of_categories']} categories. The classifier was loaded from disk and reproduced every stored validation prediction.

Validation was deterministically stratified into {dataset['calibration_rows']:,} calibration rows and {dataset['threshold_selection_rows']:,} threshold-selection rows. Temperature fitting used only the first subset. The calibration decision and production policy used validation only and were saved before the test arrays were loaded. The untouched test set contains {dataset['test_rows']:,} products.

## 2. Final Test Performance

- Accuracy: {test_metrics['accuracy']:.6f}
- Macro precision: {test_metrics['macro_precision']:.6f}
- Macro recall: {test_metrics['macro_recall']:.6f}
- Macro F1: {test_metrics['macro_f1']:.6f}
- Weighted precision: {test_metrics['weighted_precision']:.6f}
- Weighted recall: {test_metrics['weighted_recall']:.6f}
- Weighted F1: {test_metrics['weighted_f1']:.6f}

Macro F1 remains central because each category contributes equally despite the strongly imbalanced support distribution.

## 3. Per-Category Performance

{_category_table(category_performance)}

The Spearman association between training support and test F1 is {support_relationship['spearman_training_support_vs_test_f1']:.4f}; the Pearson association using log10 training support is {support_relationship['pearson_log_training_support_vs_test_f1']:.4f}. With ten categories these are descriptive diagnostics, not causal evidence.

## 4. Probability Calibration

On the held-out threshold-selection half of validation, raw probabilities have ECE {raw['expected_calibration_error']:.6f}, multiclass Brier error {raw['multiclass_brier_score']:.6f}, and NLL {raw['negative_log_loss']:.6f}. Candidate temperature scaling gives ECE {scaled['expected_calibration_error']:.6f}, Brier error {scaled['multiclass_brier_score']:.6f}, and NLL {scaled['negative_log_loss']:.6f}.

**Decision:** `{calibration_decision['method']}`. {calibration_decision['decision_reason']} The fitted candidate temperature was {calibration_decision['fitted_temperature_considered']:.6f}; the deployed temperature is {calibration_decision['temperature']:.6f}.

![Validation reliability](figures/validation_reliability.png)

## 5. Production Safeguard

The fixed rule automatically assigns a category only when top probability is at least **{policy['confidence_threshold']:.2f}**{f" and the top-two margin is at least **{policy['margin_threshold']:.2f}**" if policy['use_margin_threshold'] else ""}. Otherwise it returns `MANUAL_REVIEW`. {policy['margin_decision_reason']}

Validation selected this operating point at {_percentage(validation_safeguard['coverage'])} coverage and {_percentage(validation_safeguard['accepted_accuracy'])} accepted accuracy. Applied unchanged to test, it achieved:

- Coverage: {_percentage(test_safeguard['coverage'])} ({test_safeguard['automatically_accepted_products']:,} products)
- Manual-review rate: {_percentage(test_safeguard['abstention_rate'])} ({test_safeguard['manual_review_products']:,} products)
- Accepted-prediction accuracy: {_percentage(test_safeguard['accepted_accuracy'])}
- Incorrect automatic assignments: {test_safeguard['incorrect_auto_assignments']}
- Rejected-prediction accuracy: {_percentage(test_safeguard['rejected_accuracy'])}

Rejected predictions are expected to be harder: comparing their accuracy with accepted accuracy tests whether confidence successfully concentrates risk in the manual-review queue.

## 6. Confidence-Coverage Trade-off

Raising the threshold reduces incorrect automatic assignments but sends more products to review; lowering it increases automation but accepts more error risk. The probability-only point is the lowest validation threshold reaching the empirically chosen 99% accepted-accuracy operating target while keeping at least 80% coverage. At {policy['confidence_threshold']:.2f} it produced {probability_point['coverage'] * 100:.2f}% coverage, {probability_point['accepted_accuracy'] * 100:.2f}% accepted accuracy, and {probability_point['incorrect_auto_assignments']} automatic errors on the threshold-selection subset. {margin_tradeoff} Both choices were fixed before test access.

![Threshold and coverage](figures/threshold_vs_coverage.png)

![Threshold and accepted accuracy](figures/threshold_vs_accepted_accuracy.png)

## 7. Error Analysis

The most frequent directed confusion pairs were:

{chr(10).join(confusion_lines)}

{failure_sections}

![Normalized confusion matrix](figures/test_confusion_matrix_normalized.png)

## 8. High-Confidence Errors

There are {high_confidence_count} incorrect predictions in the saved high-confidence slice; the maximum wrong-prediction confidence is {maximum_error_confidence:.6f}. These matter because confidence abstention cannot catch a confidently wrong decision. The recurring pairs and representative listings in `high_confidence_errors.csv` should be label-audited and monitored rather than used to retune this test evaluation.

![Confidence distributions](figures/confidence_correct_vs_incorrect.png)

## 9. Recommendations

1. Collect verified contrastive listings at the specific category boundary identified in Failure Mode 1 and add discriminating structured product attributes.
2. Apply the targeted content-quality or weak-category intervention identified in Failure Mode 2 rather than indiscriminate data collection.
3. Audit high-confidence errors for inconsistent labels and add narrowly scoped category-pair review rules where the same failure recurs.
4. Monitor coverage, accepted error rate, review volume, and calibration after deployment; revisit the threshold only with new validation data, never from this test set.

![Training support and F1](figures/training_support_vs_test_f1.png)

## 10. Limitations

This is one fixed train/validation/test split, and the calibration-policy decisions reuse separate halves of the same validation split after that split had already supported model selection. Temperature scaling is scalar and cannot repair class-specific calibration. Category IDs have no supplied human-readable taxonomy names, so semantic diagnoses rely on listing evidence and category-code boundaries. Confidence cannot eliminate high-confidence errors, and manual-review capacity and the real business cost of different mistakes were not provided. No model, hyperparameter, calibration choice, confidence threshold, or margin threshold was changed after test evaluation.
"""
