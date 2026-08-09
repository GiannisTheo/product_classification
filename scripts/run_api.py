#!/usr/bin/env python3
"""Run the development FastAPI server with the project CPU-only configuration."""

from __future__ import annotations

import logging
import sys
from pathlib import Path


PROJECT_ROOT_FOR_IMPORTS = Path(__file__).resolve().parents[1]
SRC_DIRECTORY = PROJECT_ROOT_FOR_IMPORTS / "src"
if str(SRC_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SRC_DIRECTORY))

import uvicorn

from product_classifier.config import API_HOST, API_PORT


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    uvicorn.run(
        "product_classifier.api.app:app",
        host=API_HOST,
        port=API_PORT,
        reload=False,
    )


if __name__ == "__main__":
    main()
