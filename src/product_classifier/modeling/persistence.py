"""Classifier artifact persistence helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib


def save_classifier(estimator: Any, path: Path) -> None:
    """Persist the selected fitted scikit-learn classifier."""

    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(estimator, path)
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"Classifier artifact was not written successfully: {path}")


def load_classifier(path: Path) -> Any:
    """Load a saved classifier for evaluation or future inference."""

    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Classifier artifact is missing or empty: {path}")
    return joblib.load(path)
