"""Focused tests for train-serving consistency and the frozen decision contract."""

from __future__ import annotations

import numpy as np
import pandas as pd

from product_classifier.config import (
    DECISION_POLICY_PATH,
    LABEL_MAPPING_PATH,
    MAX_INFERENCE_BATCH_SIZE,
    VALIDATION_EMBEDDINGS_PATH,
    VALIDATION_SPLIT_PATH,
)
from product_classifier.data.text import add_model_text, build_product_text
from product_classifier.embeddings.encoder import encode_texts
from product_classifier.inference.predictor import ProductCategoryPredictor
from product_classifier.inference.schemas import ProductInput
from product_classifier.modeling.calibration import apply_saved_calibration
from product_classifier.modeling.uncertainty import (
    apply_decision_policy,
    probability_diagnostics,
)
from product_classifier.utils.io import load_json


PRODUCT_FIELDS = ["product_name", "product_description", "features", "brand"]


def test_category_mapping_is_reversible() -> None:
    mapping = load_json(LABEL_MAPPING_PATH)
    category_to_label = {
        int(category): int(label)
        for category, label in mapping["category_to_label"].items()
    }
    label_to_category = {
        int(label): int(category)
        for label, category in mapping["label_to_category"].items()
    }

    assert len(category_to_label) == len(label_to_category) == mapping["number_of_labels"]
    assert all(
        label_to_category[label] == category
        for category, label in category_to_label.items()
    )


def test_text_builder_matches_offline_representation() -> None:
    validation = pd.read_csv(
        VALIDATION_SPLIT_PATH, keep_default_na=False, low_memory=False
    )
    for index in (0, 17, 1_001):
        row = validation.iloc[index]
        product = ProductInput.model_validate(row[PRODUCT_FIELDS].to_dict())
        assert build_product_text(product.model_dump()) == row["model_text"]

    sample = pd.DataFrame(
        [
            {
                "product_name": "  Example Shirt  ",
                "product_description": None,
                "features": "",
                "brand": "  Example Brand ",
            }
        ]
    )
    expected = (
        "[PRODUCT_NAME] Example Shirt\n"
        "[BRAND] Example Brand\n"
        "[DESCRIPTION]\n"
        "[FEATURES]"
    )
    assert build_product_text(sample.iloc[0].to_dict()) == expected
    assert add_model_text(sample).iloc[0]["model_text"] == expected


def test_predictor_loads_frozen_cpu_artifacts(
    predictor: ProductCategoryPredictor,
) -> None:
    assert str(predictor.encoder.device) == "cpu"
    assert predictor.embedding_dimension == 384
    assert len(predictor.class_order) == len(predictor.label_to_category) == 10
    assert predictor.calibration["applied"] is False
    assert predictor.decision_policy == load_json(DECISION_POLICY_PATH)
    assert 0.0 <= predictor.decision_policy["confidence_threshold"] <= 1.0
    if predictor.decision_policy["use_margin_threshold"]:
        assert 0.0 <= predictor.decision_policy["margin_threshold"] <= 1.0


def test_prediction_structure_and_ordering(
    predictor: ProductCategoryPredictor,
) -> None:
    result = predictor.predict(
        product_name="Northstar Trail Running Shirt",
        product_description="Lightweight breathable performance shirt for adults.",
        features="Quick-dry fabric, reflective trim, short sleeves",
        brand="Northstar",
    )
    known_categories = set(predictor.label_to_category.values())
    assert result.suggested_category in known_categories
    assert result.predicted_category in known_categories | {None}
    assert 0.0 <= result.confidence <= 1.0
    assert 0.0 <= result.margin <= 1.0
    assert result.decision in {"AUTO_ACCEPT", "MANUAL_REVIEW"}
    assert result.requires_review == (result.decision == "MANUAL_REVIEW")
    assert (result.predicted_category is None) == result.requires_review
    assert result.top_predictions[0].category == result.suggested_category
    probabilities = [item.probability for item in result.top_predictions]
    assert probabilities == sorted(probabilities, reverse=True)
    assert len(probabilities) == predictor.top_k
    assert result.model_version == predictor.model_version


def test_actual_decision_policy_abstains_below_threshold() -> None:
    policy = load_json(DECISION_POLICY_PATH)
    classes = np.arange(10, dtype=np.int64)
    accepted = np.full((1, len(classes)), 0.01 / (len(classes) - 1))
    accepted[0, 0] = 0.99
    accepted /= accepted.sum(axis=1, keepdims=True)
    rejected = np.full((1, len(classes)), 1.0 / len(classes))
    assert apply_decision_policy(accepted, classes, policy)[0] == "AUTO_ACCEPT"
    assert apply_decision_policy(rejected, classes, policy)[0] == "MANUAL_REVIEW"

    if policy["use_margin_threshold"]:
        low_margin = np.zeros((1, len(classes)))
        top = float(policy["confidence_threshold"] + 0.01)
        low_margin[0, 0] = top
        low_margin[0, 1] = 1.0 - top
        assert low_margin[0, 0] - low_margin[0, 1] < policy["margin_threshold"]
        assert apply_decision_policy(low_margin, classes, policy)[0] == "MANUAL_REVIEW"


def test_batch_limit_uses_core_predictor_contract(
    predictor: ProductCategoryPredictor,
) -> None:
    product = {"product_name": "Example product"}
    too_many = [product] * (MAX_INFERENCE_BATCH_SIZE + 1)
    try:
        predictor.predict_products(too_many)
    except ValueError as error:
        assert str(MAX_INFERENCE_BATCH_SIZE) in str(error)
    else:
        raise AssertionError("Oversized inference batch was not rejected.")


def test_online_pipeline_matches_saved_offline_validation_path(
    predictor: ProductCategoryPredictor,
) -> None:
    validation = pd.read_csv(
        VALIDATION_SPLIT_PATH, keep_default_na=False, low_memory=False
    )
    stored_embeddings = np.load(
        VALIDATION_EMBEDDINGS_PATH, mmap_mode="r", allow_pickle=False
    )
    indices = np.asarray([0, 17, 1_001], dtype=np.int64)
    products = [
        ProductInput.model_validate(validation.iloc[index][PRODUCT_FIELDS].to_dict())
        for index in indices
    ]
    texts = [build_product_text(product.model_dump()) for product in products]
    for text, index in zip(texts, indices):
        assert text == validation.iloc[index]["model_text"]

    online_embeddings = encode_texts(
        texts,
        predictor.encoder,
        batch_size=len(texts),
        show_progress_bar=False,
    )
    np.testing.assert_allclose(
        online_embeddings,
        np.asarray(stored_embeddings[indices]),
        rtol=1e-5,
        atol=1e-6,
    )

    offline_raw = predictor.classifier.predict_proba(stored_embeddings[indices])
    offline_probabilities = apply_saved_calibration(
        predictor.classifier,
        stored_embeddings[indices],
        offline_raw,
        predictor.calibration,
    )
    offline_diagnostics = probability_diagnostics(
        offline_probabilities, predictor.class_order
    )
    offline_decisions = apply_decision_policy(
        offline_probabilities,
        predictor.class_order,
        predictor.decision_policy,
    )
    online_results = predictor.predict_products(products)
    for position, result in enumerate(online_results):
        label = int(offline_diagnostics["predicted_labels"][position])
        assert result.suggested_category == predictor.label_to_category[label]
        assert result.decision == offline_decisions[position]
        assert np.isclose(
            result.confidence,
            offline_diagnostics["top_probability"][position],
            rtol=1e-5,
            atol=1e-6,
        )
        assert np.isclose(
            result.margin,
            offline_diagnostics["probability_margin"][position],
            rtol=1e-5,
            atol=1e-6,
        )
        expected_top_indices = np.argsort(
            -offline_probabilities[position], kind="stable"
        )[: predictor.top_k]
        for returned, class_index in zip(
            result.top_predictions, expected_top_indices
        ):
            assert returned.category == predictor.label_to_category[
                int(predictor.class_order[class_index])
            ]
            assert np.isclose(
                returned.probability,
                offline_probabilities[position, class_index],
                rtol=1e-5,
                atol=1e-6,
            )
