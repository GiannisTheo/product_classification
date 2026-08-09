"""Minimal FastAPI service with lifespan-scoped production artifact loading."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse

from product_classifier.inference.predictor import ProductCategoryPredictor
from product_classifier.inference.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictionResult,
    ProductInput,
)


LOGGER = logging.getLogger(__name__)


class PrettyJSONResponse(JSONResponse):
    """Render terminal-friendly JSON with indentation and a final newline."""

    def render(self, content: object) -> bytes:
        return (
            json.dumps(content, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
        ).encode("utf-8")


async def _get_predictor(request: Request) -> ProductCategoryPredictor:
    predictor = getattr(request.app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Prediction service is not ready.",
        )
    return predictor


def create_app(
    predictor_loader: Callable[[], ProductCategoryPredictor] | None = None,
) -> FastAPI:
    """Create an application whose expensive artifacts load once per lifespan."""

    load_predictor = predictor_loader or ProductCategoryPredictor.load

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        LOGGER.info("Starting product-category inference service")
        try:
            application.state.predictor = load_predictor()
        except Exception:
            LOGGER.exception("Application startup failed while loading model artifacts")
            raise
        LOGGER.info("Product-category inference service is ready on CPU")
        try:
            yield
        finally:
            application.state.predictor = None
            LOGGER.info("Product-category inference service stopped")

    application = FastAPI(
        title="Product Category Classification API",
        version="1.0.0",
        description=(
            "CPU-only product categorization using the frozen MiniLM encoder, saved "
            "linear classifier, and validation-selected abstention policy."
        ),
        lifespan=lifespan,
        default_response_class=PrettyJSONResponse,
    )

    @application.get(
        "/health",
        response_model=HealthResponse,
        summary="Check inference readiness",
        description="Confirms that both production models were loaded on CPU.",
    )
    async def health(
        predictor: ProductCategoryPredictor = Depends(_get_predictor),
    ) -> HealthResponse:
        return HealthResponse.model_validate(predictor.health())

    @application.get(
        "/model-info",
        response_model=ModelInfoResponse,
        summary="Inspect safe model metadata",
        description="Returns concise model and safeguard metadata without local paths.",
    )
    async def model_info(
        predictor: ProductCategoryPredictor = Depends(_get_predictor),
    ) -> ModelInfoResponse:
        return ModelInfoResponse.model_validate(predictor.model_info())

    @application.post(
        "/predict",
        response_model=PredictionResult,
        summary="Classify one product",
        description=(
            "Returns an assigned category only for AUTO_ACCEPT. MANUAL_REVIEW returns "
            "the model output separately as suggested_category."
        ),
    )
    async def predict(
        product: ProductInput,
        predictor: ProductCategoryPredictor = Depends(_get_predictor),
    ) -> PredictionResult:
        try:
            return predictor.predict(product)
        except Exception as error:
            LOGGER.exception(
                "Single-product inference failed: product_name_length=%d",
                len(product.product_name),
            )
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Product prediction failed.",
            ) from error

    @application.post(
        "/predict/batch",
        response_model=BatchPredictionResponse,
        summary="Classify a bounded product batch",
        description=(
            "Encodes the batch together on CPU, preserves request order, and returns "
            "one safeguard-aware result per product."
        ),
    )
    async def predict_batch(
        request: BatchPredictionRequest,
        predictor: ProductCategoryPredictor = Depends(_get_predictor),
    ) -> BatchPredictionResponse:
        try:
            results = predictor.predict_products(request.products)
            return BatchPredictionResponse(predictions=results)
        except Exception as error:
            LOGGER.exception("Batch inference failed: batch_size=%d", len(request.products))
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Batch prediction failed.",
            ) from error

    return application


app = create_app()
