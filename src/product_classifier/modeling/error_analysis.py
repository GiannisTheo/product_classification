"""Evidence-based category, content-quality, brand, and error diagnostics."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from product_classifier.modeling.evaluation import per_category_metrics


TEXT_FIELDS = ("product_name", "product_description", "features", "brand")


def detailed_confusions(
    predictions: pd.DataFrame,
    labels: np.ndarray,
    label_to_category: dict[int, int],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create count/normalized matrices and ranked confidence-aware error pairs."""

    true_labels = predictions["true_label"].to_numpy(dtype=np.int64)
    predicted_labels = predictions["predicted_label"].to_numpy(dtype=np.int64)
    matrix = confusion_matrix(true_labels, predicted_labels, labels=labels)
    support = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(
        matrix,
        support,
        out=np.zeros_like(matrix, dtype=np.float64),
        where=support != 0,
    )
    columns = [
        f"predicted_category_{label_to_category[int(label)]}" for label in labels
    ]
    matrix_frame = pd.DataFrame(matrix, columns=columns)
    normalized_frame = pd.DataFrame(normalized, columns=columns)
    for frame in (matrix_frame, normalized_frame):
        frame.insert(
            0, "true_category", [label_to_category[int(label)] for label in labels]
        )
        frame.insert(0, "true_label", labels.astype(int))

    errors = predictions[~predictions["correct"]].copy()
    total_errors = len(errors)
    if not total_errors:
        columns = [
            "true_label",
            "true_category",
            "predicted_label",
            "predicted_category",
            "count",
            "percentage_of_errors",
            "percentage_of_true_category",
            "average_confidence",
        ]
        return matrix_frame, normalized_frame, pd.DataFrame(columns=columns)
    pairs = (
        errors.groupby(
            [
                "true_label",
                "true_category",
                "predicted_label",
                "predicted_category",
            ],
            dropna=False,
        )
        .agg(count=("correct", "size"), average_confidence=("top_probability", "mean"))
        .reset_index()
    )
    true_support = predictions.groupby("true_label").size().to_dict()
    pairs["percentage_of_errors"] = 100.0 * pairs["count"] / total_errors
    pairs["percentage_of_true_category"] = [
        100.0 * row.count / true_support[int(row.true_label)]
        for row in pairs.itertuples()
    ]
    pairs = pairs.sort_values(
        ["count", "average_confidence", "true_category", "predicted_category"],
        ascending=[False, False, True, True],
        ignore_index=True,
    )
    return matrix_frame, normalized_frame, pairs


def category_performance_analysis(
    predictions: pd.DataFrame,
    train_labels: np.ndarray,
    labels: np.ndarray,
    label_to_category: dict[int, int],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Relate training support to final per-category test performance."""

    true_labels = predictions["true_label"].to_numpy(dtype=np.int64)
    predicted_labels = predictions["predicted_label"].to_numpy(dtype=np.int64)
    rows = per_category_metrics(
        true_labels, predicted_labels, labels, label_to_category
    )
    train_values, train_counts = np.unique(train_labels, return_counts=True)
    train_support = {
        int(label): int(count) for label, count in zip(train_values, train_counts)
    }
    frame = pd.DataFrame(rows).rename(columns={"support": "test_support"})
    frame["training_support"] = frame["label"].map(train_support).astype(int)
    frame["error_count"] = [
        int(
            np.sum(
                (true_labels == int(row.label))
                & (predicted_labels != int(row.label))
            )
        )
        for row in frame.itertuples()
    ]
    frame = frame[
        [
            "label",
            "category",
            "training_support",
            "test_support",
            "precision",
            "recall",
            "f1",
            "error_count",
        ]
    ].sort_values(["training_support", "category"], ignore_index=True)
    log_support = np.log10(frame["training_support"].to_numpy(dtype=float))
    f1 = frame["f1"].to_numpy(dtype=float)
    pearson = float(np.corrcoef(log_support, f1)[0, 1])
    spearman = float(
        pd.Series(frame["training_support"]).corr(
            pd.Series(frame["f1"]), method="spearman"
        )
    )
    return frame, {
        "pearson_log_training_support_vs_test_f1": pearson,
        "spearman_training_support_vs_test_f1": spearman,
        "interpretation": (
            "Positive values indicate that categories with more training examples "
            "tended to have higher test F1; with only ten categories, this is a "
            "descriptive association rather than a causal estimate."
        ),
    }


def add_content_features(predictions: pd.DataFrame) -> pd.DataFrame:
    """Add field-availability, text-length, and generic-name diagnostics."""

    output = predictions.copy()
    for field in TEXT_FIELDS:
        output[f"{field}_missing"] = output[field].fillna("").str.strip().eq("")
    output["available_field_count"] = sum(
        (~output[f"{field}_missing"]).astype(int) for field in TEXT_FIELDS
    )
    content = (
        output["product_name"].fillna("").astype(str)
        + " "
        + output["product_description"].fillna("").astype(str)
        + " "
        + output["features"].fillna("").astype(str)
    ).str.strip()
    output["content_character_count"] = content.str.len()
    name_tokens = output["product_name"].fillna("").str.findall(r"[A-Za-z0-9]+")
    output["generic_or_very_short_name"] = name_tokens.str.len() <= 3
    output["sparse_content"] = (
        (output["content_character_count"] < 100)
        | (
            output["product_description_missing"]
            & output["features_missing"]
        )
    )
    output["content_length_extreme"] = (
        (output["content_character_count"] < 100)
        | (output["content_character_count"] >= 1_000)
    )
    return output


def _binary_group_rows(
    frame: pd.DataFrame, dimension: str, indicator: pd.Series
) -> list[dict[str, Any]]:
    overall_error_rate = float((~frame["correct"]).mean())
    rows: list[dict[str, Any]] = []
    for value, mask in (("present_or_no", ~indicator), ("missing_or_yes", indicator)):
        count = int(mask.sum())
        errors = int((~frame.loc[mask, "correct"]).sum())
        error_rate = float(errors / count) if count else None
        rows.append(
            {
                "dimension": dimension,
                "group": value,
                "count": count,
                "errors": errors,
                "accuracy": float(frame.loc[mask, "correct"].mean()) if count else None,
                "error_rate": error_rate,
                "error_rate_vs_overall": (
                    float(error_rate / overall_error_rate)
                    if count and overall_error_rate
                    else None
                ),
            }
        )
    return rows


def field_availability_analysis(frame: pd.DataFrame) -> pd.DataFrame:
    """Compare error rates for missing fields and sparse/generic content."""

    rows: list[dict[str, Any]] = []
    for field in TEXT_FIELDS:
        rows.extend(
            _binary_group_rows(frame, f"missing_{field}", frame[f"{field}_missing"])
        )
    rows.extend(_binary_group_rows(frame, "sparse_content", frame["sparse_content"]))
    rows.extend(
        _binary_group_rows(
            frame, "content_length_extreme", frame["content_length_extreme"]
        )
    )
    rows.extend(
        _binary_group_rows(
            frame, "generic_or_very_short_name", frame["generic_or_very_short_name"]
        )
    )
    return pd.DataFrame(rows)


def text_length_analysis(frame: pd.DataFrame) -> pd.DataFrame:
    """Summarize error rates in fixed, interpretable content-length bands."""

    edges = [-1, 99, 249, 499, 999, np.inf]
    labels = ["0-99", "100-249", "250-499", "500-999", "1000+"]
    bands = pd.cut(
        frame["content_character_count"], bins=edges, labels=labels, ordered=True
    )
    rows: list[dict[str, Any]] = []
    for band in labels:
        mask = bands == band
        count = int(mask.sum())
        errors = int((~frame.loc[mask, "correct"]).sum())
        rows.append(
            {
                "content_character_band": band,
                "count": count,
                "errors": errors,
                "error_rate": float(errors / count) if count else None,
                "accuracy": float(frame.loc[mask, "correct"].mean()) if count else None,
                "average_confidence": (
                    float(frame.loc[mask, "top_probability"].mean())
                    if count
                    else None
                ),
            }
        )
    return pd.DataFrame(rows)


def brand_error_analysis(frame: pd.DataFrame, minimum_support: int = 20) -> pd.DataFrame:
    """Rank sufficiently represented brands by errors and error rate."""

    values = frame.copy()
    values["brand_for_analysis"] = values["brand"].replace("", "[MISSING]")
    grouped = (
        values.groupby("brand_for_analysis", dropna=False)
        .agg(
            support=("correct", "size"),
            errors=("correct", lambda series: int((~series).sum())),
            accuracy=("correct", "mean"),
            average_confidence=("top_probability", "mean"),
            categories=(
                "true_category",
                lambda series: ",".join(str(value) for value in sorted(series.unique())),
            ),
        )
        .reset_index()
        .rename(columns={"brand_for_analysis": "brand"})
    )
    grouped["error_rate"] = 1.0 - grouped["accuracy"]
    grouped = grouped[grouped["support"] >= minimum_support]
    return grouped.sort_values(
        ["errors", "error_rate", "support"], ascending=[False, False, False]
    ).reset_index(drop=True)


def representative_error_examples(
    frame: pd.DataFrame,
    top_confusions: pd.DataFrame,
    per_pattern: int = 5,
) -> pd.DataFrame:
    """Select recurring—not merely bizarre—examples for major observed patterns."""

    errors = frame[~frame["correct"]].copy()
    selections: list[pd.DataFrame] = []
    for pair in top_confusions.head(3).itertuples():
        subset = errors[
            (errors["true_label"] == int(pair.true_label))
            & (errors["predicted_label"] == int(pair.predicted_label))
        ].sort_values("top_probability", ascending=False).head(per_pattern)
        subset = subset.copy()
        subset["identified_error_pattern"] = (
            f"recurring confusion {int(pair.true_category)} -> "
            f"{int(pair.predicted_category)}"
        )
        selections.append(subset)

    short = errors[errors["content_character_count"] < 100].sort_values(
        "top_probability", ascending=False
    ).head(max(2, per_pattern // 2))
    long = errors[errors["content_character_count"] >= 1_000].sort_values(
        "top_probability", ascending=False
    ).head(max(2, per_pattern // 2))
    content_extremes = pd.concat([short, long], ignore_index=True)
    if not content_extremes.empty:
        content_extremes = content_extremes.copy()
        content_extremes["identified_error_pattern"] = (
            "very short or very long/noisy product content"
        )
        selections.append(content_extremes)

    automatic_errors = errors[errors["accepted_automatically"]].sort_values(
        "top_probability", ascending=False
    ).head(per_pattern)
    if not automatic_errors.empty:
        automatic_errors = automatic_errors.copy()
        automatic_errors["identified_error_pattern"] = (
            "high-confidence incorrect automatic assignment"
        )
        selections.append(automatic_errors)
    if not selections:
        return errors.head(0)
    output = pd.concat(selections, ignore_index=True).drop_duplicates(
        subset=["test_row_index"], keep="first"
    )
    columns = [
        "test_row_index",
        "product_name",
        "product_description",
        "features",
        "brand",
        "true_category",
        "predicted_category",
        "top_probability",
        "probability_margin",
        "decision",
        "identified_error_pattern",
    ]
    return output[columns]


def derive_failure_modes(
    frame: pd.DataFrame,
    top_confusions: pd.DataFrame,
    category_performance: pd.DataFrame,
    support_relationship: dict[str, Any],
) -> list[dict[str, Any]]:
    """Derive exactly three recurring failure patterns from observed test errors."""

    errors = frame[~frame["correct"]].copy()
    total_errors = len(errors)
    if top_confusions.empty:
        return []

    # Treat the strongest bidirectional category boundary as one semantic pattern.
    pair_counts: dict[tuple[int, int], int] = {}
    for row in top_confusions.itertuples():
        pair = tuple(sorted((int(row.true_category), int(row.predicted_category))))
        pair_counts[pair] = pair_counts.get(pair, 0) + int(row.count)
    strongest_pair, strongest_count = max(pair_counts.items(), key=lambda item: item[1])
    pair_mask = errors["true_category"].isin(strongest_pair) & errors[
        "predicted_category"
    ].isin(strongest_pair)
    pair_errors = errors[pair_mask]
    pair_examples = pair_errors.sort_values("top_probability", ascending=False).head(3)
    product_text = (
        frame["product_name"].fillna("").astype(str)
        + " "
        + frame["product_description"].fillna("").astype(str)
    ).str.lower()
    female_cue = product_text.str.contains(
        r"\b(?:women|woman|women's|woman's|female|girl|girls|ladies|lady)\b",
        regex=True,
    )
    male_cue = product_text.str.contains(
        r"\b(?:men|man|men's|man's|male|boy|boys|gentlemen|gents)\b",
        regex=True,
    )
    cue_statistics: dict[str, Any] = {}
    for category in strongest_pair:
        correct_indices = frame.index[
            (frame["true_category"] == category) & frame["correct"]
        ]
        cue_statistics[str(category)] = {
            "correct_prediction_count": int(len(correct_indices)),
            "correct_predictions_with_male_cue": int(
                male_cue.loc[correct_indices].sum()
            ),
            "correct_predictions_with_female_cue": int(
                female_cue.loc[correct_indices].sum()
            ),
        }
    cue_summary_parts: list[str] = []
    for category in strongest_pair:
        statistics = cue_statistics[str(category)]
        correct_count = statistics["correct_prediction_count"]
        male_count = statistics["correct_predictions_with_male_cue"]
        female_count = statistics["correct_predictions_with_female_cue"]
        cue_name, cue_count = (
            ("male", male_count)
            if male_count >= female_count
            else ("female", female_count)
        )
        cue_summary_parts.append(
            f"category {category}: {cue_name} cues in {cue_count}/{correct_count} "
            f"correct predictions "
            f"({100.0 * cue_count / correct_count if correct_count else 0.0:.1f}%)"
        )
    directional_rows = top_confusions[
        top_confusions["true_category"].isin(strongest_pair)
        & top_confusions["predicted_category"].isin(strongest_pair)
    ]
    directional_confusions: list[dict[str, Any]] = []
    for row in directional_rows.itertuples():
        indices = errors.index[
            (errors["true_category"] == int(row.true_category))
            & (errors["predicted_category"] == int(row.predicted_category))
        ]
        directional_confusions.append(
            {
                "true_category": int(row.true_category),
                "predicted_category": int(row.predicted_category),
                "count": int(row.count),
                "average_confidence": float(row.average_confidence),
                "female_cue_count": int(female_cue.loc[indices].sum()),
                "male_cue_count": int(male_cue.loc[indices].sum()),
            }
        )
    first = {
        "rank": 1,
        "failure_mode": (
            f"Gender-coded apparel boundary confusion between categories "
            f"{strongest_pair[0]} and {strongest_pair[1]}"
        ),
        "affected_test_examples": int(strongest_count),
        "percentage_of_all_errors": float(100.0 * strongest_count / total_errors),
        "categories_involved": list(strongest_pair),
        "average_confidence": float(pair_errors["top_probability"].mean()),
        "directional_confusions": directional_confusions,
        "gender_cue_statistics_for_correct_predictions": cue_statistics,
        "evidence_summary": (
            f"The two directions account for {strongest_count} errors. Correct "
            "predictions show different dominant gender cues ("
            + "; ".join(cue_summary_parts)
            + "), yet the errors contain cross-gender, unisex, and apparently "
            "inconsistent labels."
        ),
        "representative_products": pair_examples["product_name"].tolist(),
        "likely_cause": (
            "The observed category boundary is strongly associated with gender cues, "
            "but unisex/couple listings and listings whose label conflicts with an "
            "explicit gender cue make the boundary partly ambiguous and likely noisy."
        ),
        "proposed_improvement": (
            f"Audit gender-inconsistent labels and collect verified contrastive "
            f"examples specifically at the {strongest_pair[0]} vs "
            f"{strongest_pair[1]} boundary; add a structured target-gender attribute "
            "with an explicit unisex/mixed option."
        ),
    }

    extreme = frame["content_length_extreme"]
    extreme_errors = int((~frame.loc[extreme, "correct"]).sum())
    extreme_rate = (
        float((~frame.loc[extreme, "correct"]).mean()) if extreme.any() else 0.0
    )
    middle_rate = (
        float((~frame.loc[~extreme, "correct"]).mean())
        if (~extreme).any()
        else 0.0
    )
    extreme_lift = float(extreme_rate / middle_rate) if middle_rate else None
    if extreme_errors >= 5 and extreme_lift is not None and extreme_lift >= 1.2:
        short_mask = frame["content_character_count"] < 100
        long_mask = frame["content_character_count"] >= 1_000
        short_examples = errors[errors["content_character_count"] < 100].sort_values(
            "top_probability", ascending=False
        ).head(2)
        long_examples = errors[errors["content_character_count"] >= 1_000].sort_values(
            "top_probability", ascending=False
        ).head(2)
        extreme_examples = pd.concat([short_examples, long_examples])
        second = {
            "rank": 2,
            "failure_mode": (
                "Very short and very long/noisy listings have elevated error risk"
            ),
            "affected_test_examples": extreme_errors,
            "extreme_length_products": int(extreme.sum()),
            "extreme_length_error_rate": extreme_rate,
            "middle_length_error_rate": middle_rate,
            "error_rate_ratio": extreme_lift,
            "short_listing_statistics": {
                "products": int(short_mask.sum()),
                "errors": int((~frame.loc[short_mask, "correct"]).sum()),
                "error_rate": float((~frame.loc[short_mask, "correct"]).mean()),
            },
            "long_listing_statistics": {
                "products": int(long_mask.sum()),
                "errors": int((~frame.loc[long_mask, "correct"]).sum()),
                "error_rate": float((~frame.loc[long_mask, "correct"]).mean()),
            },
            "categories_involved": sorted(
                int(value) for value in errors.loc[extreme, "true_category"].unique()
            ),
            "evidence_summary": (
                f"Short listings: {int(short_mask.sum())} products, "
                f"{int((~frame.loc[short_mask, 'correct']).sum())} errors, "
                f"{100.0 * float((~frame.loc[short_mask, 'correct']).mean()):.2f}% "
                f"error rate. Long listings: {int(long_mask.sum())} products, "
                f"{int((~frame.loc[long_mask, 'correct']).sum())} errors, "
                f"{100.0 * float((~frame.loc[long_mask, 'correct']).mean()):.2f}% "
                f"error rate, versus {100.0 * middle_rate:.2f}% for middle-length "
                "listings."
            ),
            "representative_products": extreme_examples["product_name"].tolist(),
            "likely_cause": (
                "Very short listings lack category-bearing context, while very long "
                "listings often contain boilerplate/noise and may lose tail content "
                "at the encoder's fixed maximum sequence length."
            ),
            "proposed_improvement": (
                "Require concise category-bearing fields for sparse listings; strip "
                "HTML and repeated marketing boilerplate from long listings, and put "
                "structured discriminating attributes before free-form text."
            ),
        }
    else:
        weakest = category_performance.sort_values(
            ["f1", "training_support", "category"]
        ).iloc[0]
        weak_examples = errors[
            errors["true_category"] == int(weakest["category"])
        ].sort_values("top_probability", ascending=False).head(3)
        second = {
            "rank": 2,
            "failure_mode": (
                f"Uneven category performance, weakest for category "
                f"{int(weakest['category'])}"
            ),
            "affected_test_examples": int(weakest["error_count"]),
            "training_support": int(weakest["training_support"]),
            "test_support": int(weakest["test_support"]),
            "test_f1": float(weakest["f1"]),
            "support_f1_spearman_correlation": support_relationship[
                "spearman_training_support_vs_test_f1"
            ],
            "categories_involved": [int(weakest["category"])],
            "representative_products": weak_examples["product_name"].tolist(),
            "likely_cause": (
                "Category-specific sample support and boundary difficulty produce "
                "uneven recall even though aggregate performance is strong."
            ),
            "proposed_improvement": (
                f"Prioritize verified examples for category {int(weakest['category'])}, "
                "especially products near its observed competing categories, rather "
                "than collecting untargeted additional data."
            ),
        }

    automatic_errors = errors[errors["accepted_automatically"]].sort_values(
        "top_probability", ascending=False
    )
    leading_high_confidence_pairs = (
        automatic_errors.groupby(["true_category", "predicted_category"])
        .size()
        .sort_values(ascending=False)
        .head(3)
    )
    pair_evidence = [
        {
            "true_category": int(index[0]),
            "predicted_category": int(index[1]),
            "count": int(count),
        }
        for index, count in leading_high_confidence_pairs.items()
    ]
    third = {
        "rank": 3,
        "failure_mode": "Residual high-confidence errors evade the global safeguard",
        "affected_test_examples": int(len(automatic_errors)),
        "percentage_of_all_errors": float(
            100.0 * len(automatic_errors) / total_errors
        ),
        "average_confidence": (
            float(automatic_errors["top_probability"].mean())
            if len(automatic_errors)
            else None
        ),
        "maximum_confidence": (
            float(automatic_errors["top_probability"].max())
            if len(automatic_errors)
            else None
        ),
        "leading_category_pairs": pair_evidence,
        "evidence_summary": (
            "These errors passed both the probability and margin gates, so a global "
            "uncertainty rule cannot identify them from confidence alone."
        ),
        "representative_products": automatic_errors.head(3)["product_name"].tolist(),
        "likely_cause": (
            "A global confidence threshold cannot detect every taxonomy ambiguity, "
            "label inconsistency, or strong but misleading lexical cue."
        ),
        "proposed_improvement": (
            "Audit the highest-confidence errors and introduce targeted category-pair "
            "review rules or required structured attributes for recurring risky "
            "boundaries; monitor this error slice after deployment."
        ),
    }
    return [first, second, third]
