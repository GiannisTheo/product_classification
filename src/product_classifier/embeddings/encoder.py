"""CPU-only Sentence Transformer loading and frozen text encoding."""

from __future__ import annotations

import importlib.metadata as importlib_metadata
from collections.abc import Sequence
from typing import Any

import numpy as np

from product_classifier.config import (
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_DEVICE,
    EMBEDDING_MODEL_NAME,
    NORMALIZE_EMBEDDINGS,
)


def _import_embedding_dependencies() -> tuple[Any, Any]:
    """Import embedding dependencies with an actionable installation error."""

    try:
        import torch
        from sentence_transformers import SentenceTransformer
    except ImportError as error:
        raise RuntimeError(
            "Embedding dependencies are unavailable. Run "
            "scripts/install_dependencies.sh to install CPU-only PyTorch and "
            f"Sentence Transformers. Underlying import error: {error}"
        ) from error
    return torch, SentenceTransformer


def validate_cpu_only_environment() -> dict[str, Any]:
    """Reject CUDA-enabled Torch builds and describe the CPU environment."""

    torch, _ = _import_embedding_dependencies()
    if EMBEDDING_DEVICE != "cpu":
        raise RuntimeError(
            f"EMBEDDING_DEVICE must be 'cpu'; found {EMBEDDING_DEVICE!r}."
        )
    if torch.version.cuda is not None:
        raise RuntimeError(
            "A CUDA-enabled PyTorch build is installed. This project requires the "
            "official CPU-only PyTorch build; run scripts/install_dependencies.sh "
            "in a clean environment."
        )

    return {
        "torch_version": str(torch.__version__),
        "torch_cuda_build_version": None,
        "sentence_transformers_version": importlib_metadata.version(
            "sentence-transformers"
        ),
        "transformers_version": importlib_metadata.version("transformers"),
        "numpy_version": np.__version__,
    }


def load_encoder(
    model_name: str = EMBEDDING_MODEL_NAME,
    revision: str | None = None,
) -> Any:
    """Load an optionally revision-pinned Sentence Transformer on CPU and freeze it."""

    _, sentence_transformer = _import_embedding_dependencies()
    validate_cpu_only_environment()
    model = sentence_transformer(
        model_name,
        device=EMBEDDING_DEVICE,
        revision=revision,
    )
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    if str(model.device) != EMBEDDING_DEVICE:
        raise RuntimeError(
            f"Encoder loaded on {model.device!s}; required device is {EMBEDDING_DEVICE!r}."
        )
    return model


def encode_texts(
    texts: Sequence[str],
    model: Any,
    batch_size: int = EMBEDDING_BATCH_SIZE,
    normalize_embeddings: bool = NORMALIZE_EMBEDDINGS,
    show_progress_bar: bool = True,
) -> np.ndarray:
    """Encode ordered text on CPU in inference mode and return a NumPy matrix."""

    if batch_size <= 0:
        raise ValueError("Embedding batch size must be positive.")
    if not texts:
        raise ValueError("At least one text is required for embedding generation.")
    if any(not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError("Embedding input contains a missing, non-string, or empty text.")
    if str(model.device) != EMBEDDING_DEVICE:
        raise RuntimeError(
            f"Encoder device changed to {model.device!s}; CPU execution is required."
        )

    torch, _ = _import_embedding_dependencies()
    with torch.inference_mode():
        embeddings = model.encode(
            list(texts),
            batch_size=batch_size,
            show_progress_bar=show_progress_bar,
            convert_to_numpy=True,
            normalize_embeddings=normalize_embeddings,
            device=EMBEDDING_DEVICE,
        )

    array = np.asarray(embeddings)
    if array.ndim != 2 or array.shape[0] != len(texts):
        raise RuntimeError(
            "Encoder returned an unexpected shape: "
            f"{array.shape} for {len(texts)} input texts."
        )
    return array


def encoder_metadata(model: Any) -> dict[str, Any]:
    """Collect reusable model details without hard-coding embedding dimensions."""

    dimension = model.get_sentence_embedding_dimension()
    if dimension is None:
        raise RuntimeError("The encoder did not report a sentence embedding dimension.")

    revision = None
    try:
        revision = model[0].auto_model.config._commit_hash
    except (AttributeError, IndexError, TypeError):
        pass

    parameters = list(model.parameters())
    return {
        "embedding_dimension": int(dimension),
        "maximum_sequence_length": int(model.max_seq_length),
        "model_revision": str(revision) if revision else None,
        "parameter_count": int(sum(parameter.numel() for parameter in parameters)),
        "trainable_parameter_count": int(
            sum(parameter.numel() for parameter in parameters if parameter.requires_grad)
        ),
        "evaluation_mode": not bool(model.training),
        "all_parameters_frozen": not any(
            parameter.requires_grad for parameter in parameters
        ),
        "device": str(model.device),
    }
