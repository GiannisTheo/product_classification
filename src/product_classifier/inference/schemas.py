"""Validated product inputs and structured inference outputs."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from product_classifier.config import MAX_INFERENCE_BATCH_SIZE


Decision = Literal["AUTO_ACCEPT", "MANUAL_REVIEW"]


class ProductInput(BaseModel):
    """Predictor fields using the same four text sources used during training."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        json_schema_extra={
            "example": {
                "product_name": "Northstar Trail Running Shirt",
                "product_description": "Lightweight breathable performance shirt.",
                "features": "Quick-dry fabric, reflective trim",
                "brand": "Northstar",
            }
        },
    )

    product_name: str = Field(
        min_length=1,
        max_length=2_000,
        description="Non-empty product name used by the classifier.",
    )
    product_description: str | None = Field(
        default=None,
        max_length=50_000,
        description="Optional free-form product description; missing becomes empty text.",
    )
    features: str | None = Field(
        default=None,
        max_length=50_000,
        description="Optional product features; missing becomes empty text.",
    )
    brand: str | None = Field(
        default=None,
        max_length=2_000,
        description="Optional brand; unknown or missing brands are accepted.",
    )


class TopPrediction(BaseModel):
    """One original category candidate and its deployed probability."""

    category: str
    probability: float = Field(ge=0.0, le=1.0)


class PredictionResult(BaseModel):
    """Separate the model suggestion from the safe business assignment."""

    predicted_category: str | None = Field(
        description="Assigned original category, or null when manual review is required."
    )
    suggested_category: str = Field(
        description="The model's top original category regardless of safeguard outcome."
    )
    decision: Decision
    confidence: float = Field(ge=0.0, le=1.0)
    margin: float = Field(ge=0.0, le=1.0)
    requires_review: bool
    top_predictions: list[TopPrediction]
    model_version: str


class BatchPredictionRequest(BaseModel):
    """Bounded batch input encoded together on CPU in request order."""

    model_config = ConfigDict(extra="forbid")

    products: list[ProductInput] = Field(
        min_length=1,
        max_length=MAX_INFERENCE_BATCH_SIZE,
    )


class BatchPredictionResponse(BaseModel):
    """One ordered prediction for every ordered batch input."""

    predictions: list[PredictionResult]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    model_loaded: bool
    embedding_model_loaded: bool
    device: Literal["cpu"]


class ModelInfoResponse(BaseModel):
    classifier: str
    embedding_model: str
    embedding_dimension: int
    device: Literal["cpu"]
    confidence_policy: str
    number_of_categories: int
    model_version: str
