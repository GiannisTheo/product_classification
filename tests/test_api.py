"""FastAPI lifecycle, validation, and prediction contract tests."""

from __future__ import annotations

import pandas as pd
from fastapi.testclient import TestClient

from product_classifier.api.app import create_app
from product_classifier.config import (
    MAX_INFERENCE_BATCH_SIZE,
    VALIDATION_CONFIDENCE_PATH,
    VALIDATION_SPLIT_PATH,
)
from product_classifier.inference.predictor import ProductCategoryPredictor


PRODUCT_FIELDS = ["product_name", "product_description", "features", "brand"]


def test_health_model_info_and_single_startup_load(
    predictor: ProductCategoryPredictor,
) -> None:
    load_count = 0

    def loader() -> ProductCategoryPredictor:
        nonlocal load_count
        load_count += 1
        return predictor

    app = create_app(loader)
    with TestClient(app) as client:
        first = client.get("/health")
        second = client.get("/health")
        info = client.get("/model-info")
    assert load_count == 1
    assert first.status_code == second.status_code == 200
    assert first.json() == {
        "status": "ok",
        "model_loaded": True,
        "embedding_model_loaded": True,
        "device": "cpu",
    }
    assert info.status_code == 200
    assert info.json()["classifier"] == "LogisticRegression"
    assert info.json()["embedding_dimension"] == 384
    assert info.json()["number_of_categories"] == 10
    assert info.json()["device"] == "cpu"
    assert "path" not in info.text.lower()


def test_api_prediction_and_manual_review_semantics(
    predictor: ProductCategoryPredictor,
) -> None:
    validation = pd.read_csv(
        VALIDATION_SPLIT_PATH, keep_default_na=False, low_memory=False
    )
    confidence = pd.read_csv(VALIDATION_CONFIDENCE_PATH, low_memory=False)
    policy = predictor.decision_policy
    rejected = confidence[
        (confidence["top_probability"] < policy["confidence_threshold"])
        | (
            policy["use_margin_threshold"]
            & (confidence["probability_margin"] < policy["margin_threshold"])
        )
    ].sort_values("top_probability")
    row_index = int(rejected.iloc[0]["validation_row_index"])
    product = validation.iloc[row_index][PRODUCT_FIELDS].to_dict()

    app = create_app(lambda: predictor)
    with TestClient(app) as client:
        response = client.post("/predict", json=product)
    assert response.status_code == 200
    body = response.json()
    assert body["decision"] == "MANUAL_REVIEW"
    assert body["requires_review"] is True
    assert body["predicted_category"] is None
    assert body["suggested_category"] == body["top_predictions"][0]["category"]
    probabilities = [item["probability"] for item in body["top_predictions"]]
    assert probabilities == sorted(probabilities, reverse=True)


def test_api_batch_preserves_order_and_is_bounded(
    predictor: ProductCategoryPredictor,
) -> None:
    products = [
        {
            "product_name": "Northstar Adult Performance Shirt",
            "product_description": "Breathable quick-dry training top.",
            "features": "Short sleeves, reflective trim",
            "brand": "Northstar",
        },
        {
            "product_name": "Greenleaf Flowering Plant Seeds",
            "product_description": "Seeds for a flowering garden plant.",
            "features": "Packet of 20 seeds",
            "brand": "Greenleaf",
        },
    ]
    expected = predictor.predict_products(products)
    app = create_app(lambda: predictor)
    with TestClient(app) as client:
        response = client.post("/predict/batch", json={"products": products})
        oversized = client.post(
            "/predict/batch",
            json={"products": [products[0]] * (MAX_INFERENCE_BATCH_SIZE + 1)},
        )
    assert response.status_code == 200
    body = response.json()["predictions"]
    assert [item["suggested_category"] for item in body] == [
        item.suggested_category for item in expected
    ]
    assert oversized.status_code == 422


def test_api_rejects_malformed_products(
    predictor: ProductCategoryPredictor,
) -> None:
    app = create_app(lambda: predictor)
    invalid_payloads = [
        {},
        {"product_name": "   "},
        {"product_name": 123},
        {"product_name": "Valid", "unexpected_field": "not accepted"},
    ]
    with TestClient(app) as client:
        responses = [client.post("/predict", json=payload) for payload in invalid_payloads]
    assert all(response.status_code == 422 for response in responses)
