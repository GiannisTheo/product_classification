"""One train-serving-consistent, artifact-backed product prediction pipeline."""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any

import numpy as np

from product_classifier.config import (
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_DEVICE,
    EMBEDDING_MODEL_NAME,
    MAX_INFERENCE_BATCH_SIZE,
    NORMALIZE_EMBEDDINGS,
    TOP_K_PREDICTIONS,
)
from product_classifier.data.text import build_product_text
from product_classifier.embeddings.encoder import (
    encode_texts,
    encoder_metadata,
    load_encoder,
)
from product_classifier.inference.schemas import (
    PredictionResult,
    ProductInput,
    TopPrediction,
)
from product_classifier.modeling.calibration import apply_saved_calibration
from product_classifier.modeling.persistence import (
    InferenceArtifacts,
    load_inference_artifacts,
)
from product_classifier.modeling.uncertainty import (
    apply_decision_policy,
    probability_diagnostics,
)


LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class InferenceTimings:
    """Local CPU timings kept out of the public prediction response."""

    batch_size: int
    text_construction_ms: float
    embedding_inference_ms: float
    classifier_and_decision_ms: float
    total_ms: float

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


class ProductCategoryPredictor:
    """Reusable CPU predictor backed only by the frozen production artifacts."""

    def __init__(
        self,
        artifacts: InferenceArtifacts,
        encoder: Any,
        *,
        top_k: int = TOP_K_PREDICTIONS,
    ) -> None:
        self.classifier = artifacts.classifier
        self.classifier_metadata = artifacts.classifier_metadata
        self.calibration = artifacts.calibration
        self.decision_policy = artifacts.decision_policy
        self.embedding_metadata = artifacts.embedding_metadata
        self.encoder = encoder
        self.class_order = np.asarray(self.classifier.classes_, dtype=np.int64)
        self.label_to_category = {
            int(label): str(category)
            for label, category in artifacts.label_mapping["label_to_category"].items()
        }
        self.embedding_dimension = int(self.classifier_metadata["embedding_dimension"])
        self.embedding_model_name = str(self.classifier_metadata["embedding_model"])
        self.top_k = int(top_k)
        self.model_version = self._derive_model_version(self.classifier_metadata)
        self._validate_loaded_encoder()
        if not 1 <= self.top_k <= len(self.class_order):
            raise ValueError(
                f"top_k must be between 1 and {len(self.class_order)}; got {self.top_k}."
            )

    @classmethod
    def load(cls, *, top_k: int = TOP_K_PREDICTIONS) -> ProductCategoryPredictor:
        """Fail fast on artifacts, then load the revision-pinned encoder once."""

        artifacts = load_inference_artifacts()
        cls._validate_artifact_contract(artifacts)
        model_name = str(artifacts.embedding_metadata["model_name"])
        revision = artifacts.embedding_metadata.get("model_revision")
        LOGGER.info(
            "Loading frozen embedding model on CPU: model=%s revision=%s",
            model_name,
            revision,
        )
        encoder = load_encoder(model_name=model_name, revision=revision)
        predictor = cls(artifacts, encoder, top_k=top_k)
        LOGGER.info(
            "Inference artifacts loaded: classifier=%s categories=%d dimension=%d "
            "device=cpu version=%s",
            predictor.classifier_metadata["model_type"],
            len(predictor.class_order),
            predictor.embedding_dimension,
            predictor.model_version,
        )
        return predictor

    @staticmethod
    def _derive_model_version(metadata: dict[str, Any]) -> str:
        timestamp = str(metadata["creation_timestamp_utc"])
        parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        date_version = parsed.strftime("%Y%m%dT%H%M%SZ")
        return f"{date_version}-{metadata['candidate_id']}"

    @staticmethod
    def _validate_artifact_contract(artifacts: InferenceArtifacts) -> None:
        """Verify compatibility before paying the cost of loading the encoder."""

        classifier = artifacts.classifier
        classifier_metadata = artifacts.classifier_metadata
        calibration = artifacts.calibration
        policy = artifacts.decision_policy
        mapping = artifacts.label_mapping
        embedding = artifacts.embedding_metadata
        failures: list[str] = []

        expected_count = int(mapping.get("number_of_labels", -1))
        label_to_category = {
            int(label): int(category)
            for label, category in mapping.get("label_to_category", {}).items()
        }
        category_to_label = {
            int(category): int(label)
            for category, label in mapping.get("category_to_label", {}).items()
        }
        expected_labels = np.arange(expected_count, dtype=np.int64)
        class_order = np.asarray(getattr(classifier, "classes_", []), dtype=np.int64)

        if expected_count <= 1:
            failures.append("label mapping must contain at least two categories")
        if sorted(label_to_category) != expected_labels.tolist():
            failures.append("label mapping labels are not consecutive from zero")
        if any(
            category_to_label.get(category) != label
            for label, category in label_to_category.items()
        ):
            failures.append("category_to_label is not the inverse of label_to_category")
        if not np.array_equal(class_order, expected_labels):
            failures.append("classifier class order differs from the label mapping")
        if type(classifier).__name__ != classifier_metadata.get("model_type"):
            failures.append("classifier type differs from classifier metadata")
        if not hasattr(classifier, "predict_proba"):
            failures.append("classifier does not provide native probabilities")
        stored_class_order = classifier_metadata.get("probability_output", {}).get(
            "class_order"
        )
        if stored_class_order != expected_labels.tolist():
            failures.append("classifier probability class order metadata is inconsistent")

        dimension = int(classifier_metadata.get("embedding_dimension", -1))
        if int(embedding.get("embedding_dimension", -1)) != dimension:
            failures.append("classifier and embedding dimensions differ")
        if int(getattr(classifier, "n_features_in_", -1)) != dimension:
            failures.append("classifier feature count differs from embedding dimension")
        coefficients = np.asarray(getattr(classifier, "coef_", []))
        if coefficients.shape != (expected_count, dimension):
            failures.append("classifier coefficient shape is incompatible")
        if classifier_metadata.get("embedding_model") != embedding.get("model_name"):
            failures.append("classifier and embedding model names differ")
        if classifier_metadata.get("embedding_model") != EMBEDDING_MODEL_NAME:
            failures.append("artifact embedding model differs from project configuration")
        if classifier_metadata.get("embedding_model_revision") != embedding.get(
            "model_revision"
        ):
            failures.append("classifier and embedding model revisions differ")
        if bool(classifier_metadata.get("embedding_normalized")) != bool(
            embedding.get("normalized_embeddings")
        ):
            failures.append("classifier and embedding normalization settings differ")
        if bool(embedding.get("normalized_embeddings")) != NORMALIZE_EMBEDDINGS:
            failures.append("runtime embedding normalization differs from training")
        execution = embedding.get("execution", {})
        if execution.get("device") != EMBEDDING_DEVICE:
            failures.append("embedding metadata does not require CPU")
        if execution.get("cuda_used") is not False:
            failures.append("embedding metadata does not reject CUDA use")
        if execution.get("fine_tuning_performed") is not False:
            failures.append("embedding metadata reports unexpected fine-tuning")

        if calibration.get("class_order") != expected_labels.tolist():
            failures.append("calibration class order is incompatible")
        if calibration.get("test_data_used") is not False:
            failures.append("calibration artifact is not validation-only")
        if calibration.get("applied"):
            if calibration.get("method") != "temperature_scaling":
                failures.append("unsupported applied calibration method")
            if not np.isfinite(float(calibration.get("temperature", np.nan))) or float(
                calibration.get("temperature", 0)
            ) <= 0:
                failures.append("temperature calibration parameter is invalid")
            if policy.get("confidence_source") != "temperature_scaled_probability":
                failures.append("policy confidence source skips saved calibration")
        else:
            if calibration.get("method") != "none_native_predict_proba":
                failures.append("unsupported no-calibration method")
            if not np.isclose(float(calibration.get("temperature", np.nan)), 1.0):
                failures.append("disabled calibration must have temperature 1.0")
            if policy.get("confidence_source") != "native_predict_proba":
                failures.append("policy confidence source conflicts with calibration")

        confidence_threshold = float(policy.get("confidence_threshold", np.nan))
        if not 0.0 <= confidence_threshold <= 1.0:
            failures.append("decision-policy confidence threshold is invalid")
        if policy.get("use_margin_threshold"):
            margin_threshold = float(policy.get("margin_threshold", np.nan))
            if not 0.0 <= margin_threshold <= 1.0:
                failures.append("decision-policy margin threshold is invalid")
        elif policy.get("margin_threshold") is not None:
            failures.append("disabled margin policy must not contain a threshold")
        if policy.get("accepted_decision") != "AUTO_ACCEPT":
            failures.append("decision-policy accepted outcome is unsupported")
        if policy.get("rejected_decision") != "MANUAL_REVIEW":
            failures.append("decision-policy rejected outcome is unsupported")
        if policy.get("selection_source") != "validation_threshold_selection_subset":
            failures.append("decision policy was not selected on validation")
        if policy.get("test_data_used") is not False:
            failures.append("decision policy reports test-data use")

        for parameter, expected in classifier_metadata.get("parameters", {}).items():
            if classifier.get_params().get(parameter) != expected:
                failures.append(f"classifier parameter differs: {parameter}")
        if failures:
            raise ValueError("Inference artifact compatibility failed: " + "; ".join(failures))

    def _validate_loaded_encoder(self) -> None:
        details = encoder_metadata(self.encoder)
        failures: list[str] = []
        if details["embedding_dimension"] != self.embedding_dimension:
            failures.append("loaded encoder dimension differs from classifier")
        if details["device"] != EMBEDDING_DEVICE:
            failures.append("loaded encoder is not on CPU")
        if not details["all_parameters_frozen"] or details["trainable_parameter_count"]:
            failures.append("loaded encoder has trainable parameters")
        expected_revision = self.embedding_metadata.get("model_revision")
        if expected_revision and details.get("model_revision") != expected_revision:
            failures.append("loaded encoder revision differs from embedding metadata")
        if failures:
            raise ValueError("Loaded encoder compatibility failed: " + "; ".join(failures))

    @staticmethod
    def _coerce_product(product: ProductInput | Mapping[str, Any]) -> ProductInput:
        if isinstance(product, ProductInput):
            return product
        return ProductInput.model_validate(product)

    def predict(
        self,
        product: ProductInput | Mapping[str, Any] | None = None,
        **product_fields: Any,
    ) -> PredictionResult:
        """Predict one product without requiring FastAPI."""

        if product is not None and product_fields:
            raise ValueError("Provide either a product object or keyword fields, not both.")
        value: ProductInput | Mapping[str, Any] = (
            product if product is not None else product_fields
        )
        return self.predict_products([value])[0]

    def predict_products(
        self,
        products: Sequence[ProductInput | Mapping[str, Any]],
    ) -> list[PredictionResult]:
        """Predict a bounded ordered batch and return results in input order."""

        results, timings = self.predict_products_with_timings(products)
        auto_accept_count = sum(result.decision == "AUTO_ACCEPT" for result in results)
        LOGGER.info(
            "Prediction complete: batch=%d auto_accept=%d manual_review=%d total_ms=%.1f",
            len(results),
            auto_accept_count,
            len(results) - auto_accept_count,
            timings.total_ms,
        )
        return results

    def predict_products_with_timings(
        self,
        products: Sequence[ProductInput | Mapping[str, Any]],
    ) -> tuple[list[PredictionResult], InferenceTimings]:
        """Run the same production path while returning local phase timings."""

        if not products:
            raise ValueError("At least one product is required for inference.")
        if len(products) > MAX_INFERENCE_BATCH_SIZE:
            raise ValueError(
                f"Inference batches may contain at most {MAX_INFERENCE_BATCH_SIZE} products."
            )
        total_start = time.perf_counter()
        prepared = [self._coerce_product(product) for product in products]
        texts = [build_product_text(product.model_dump()) for product in prepared]
        text_end = time.perf_counter()

        embeddings = encode_texts(
            texts,
            self.encoder,
            batch_size=min(EMBEDDING_BATCH_SIZE, len(texts)),
            normalize_embeddings=NORMALIZE_EMBEDDINGS,
            show_progress_bar=False,
        )
        embedding_end = time.perf_counter()
        if embeddings.shape != (len(texts), self.embedding_dimension):
            raise RuntimeError(
                "Runtime embeddings are incompatible with the classifier: "
                f"got {embeddings.shape}, expected {(len(texts), self.embedding_dimension)}."
            )

        raw_probabilities = np.asarray(
            self.classifier.predict_proba(embeddings), dtype=np.float64
        )
        probabilities = apply_saved_calibration(
            self.classifier,
            embeddings,
            raw_probabilities,
            self.calibration,
        )
        diagnostics = probability_diagnostics(probabilities, self.class_order)
        raw_diagnostics = probability_diagnostics(raw_probabilities, self.class_order)
        if not np.array_equal(
            diagnostics["predicted_labels"], raw_diagnostics["predicted_labels"]
        ):
            raise RuntimeError("Saved calibration unexpectedly changed predicted classes.")
        decisions = apply_decision_policy(
            probabilities,
            self.class_order,
            self.decision_policy,
        )

        results: list[PredictionResult] = []
        for row_index in range(len(prepared)):
            top_indices = np.argsort(
                -probabilities[row_index], kind="stable"
            )[: self.top_k]
            top_predictions = [
                TopPrediction(
                    category=self.label_to_category[
                        int(self.class_order[class_index])
                    ],
                    probability=float(probabilities[row_index, class_index]),
                )
                for class_index in top_indices
            ]
            suggested_category = self.label_to_category[
                int(diagnostics["predicted_labels"][row_index])
            ]
            decision = str(decisions[row_index])
            accepted = decision == self.decision_policy["accepted_decision"]
            results.append(
                PredictionResult(
                    predicted_category=suggested_category if accepted else None,
                    suggested_category=suggested_category,
                    decision=decision,
                    confidence=float(diagnostics["top_probability"][row_index]),
                    margin=float(diagnostics["probability_margin"][row_index]),
                    requires_review=not accepted,
                    top_predictions=top_predictions,
                    model_version=self.model_version,
                )
            )
        classifier_end = time.perf_counter()
        timings = InferenceTimings(
            batch_size=len(prepared),
            text_construction_ms=1_000.0 * (text_end - total_start),
            embedding_inference_ms=1_000.0 * (embedding_end - text_end),
            classifier_and_decision_ms=1_000.0 * (classifier_end - embedding_end),
            total_ms=1_000.0 * (classifier_end - total_start),
        )
        return results, timings

    def health(self) -> dict[str, Any]:
        """Return concise operational readiness without exposing local paths."""

        return {
            "status": "ok",
            "model_loaded": self.classifier is not None,
            "embedding_model_loaded": self.encoder is not None,
            "device": EMBEDDING_DEVICE,
        }

    def model_info(self) -> dict[str, Any]:
        """Return safe model and policy metadata for operational inspection."""

        margin_text = " + top-two margin" if self.decision_policy.get(
            "use_margin_threshold"
        ) else ""
        return {
            "classifier": self.classifier_metadata["model_type"],
            "embedding_model": self.embedding_model_name,
            "embedding_dimension": self.embedding_dimension,
            "device": EMBEDDING_DEVICE,
            "confidence_policy": f"validation-selected probability{margin_text} abstention",
            "number_of_categories": len(self.class_order),
            "model_version": self.model_version,
        }
