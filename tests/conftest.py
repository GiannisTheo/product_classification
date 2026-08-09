"""Shared offline, CPU-only predictor and FastAPI test fixtures."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIRECTORY = PROJECT_ROOT / "src"
if str(SRC_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SRC_DIRECTORY))

# Tests must use the already-cached, revision-pinned model without network access.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from product_classifier.inference.predictor import ProductCategoryPredictor


@pytest.fixture(scope="session")
def predictor() -> ProductCategoryPredictor:
    return ProductCategoryPredictor.load()
