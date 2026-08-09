#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3}"
PROJECT_DIRECTORY="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

"${PYTHON_BIN}" -m pip install --upgrade pip
"${PYTHON_BIN}" -m pip install --upgrade torch \
  --index-url https://download.pytorch.org/whl/cpu
"${PYTHON_BIN}" -m pip install --upgrade -r "${PROJECT_DIRECTORY}/requirements.txt"

"${PYTHON_BIN}" - <<'PY'
import importlib.metadata as metadata

import torch

if torch.version.cuda is not None:
    raise SystemExit(
        f"Expected a CPU-only PyTorch build, but CUDA build {torch.version.cuda} is installed."
    )
if torch.cuda.is_available():
    raise SystemExit("Expected CPU-only execution, but torch reports CUDA as available.")

cuda_packages = sorted(
    distribution.metadata.get("Name", "")
    for distribution in metadata.distributions()
    if distribution.metadata.get("Name", "").lower().startswith("nvidia-")
)
if cuda_packages:
    raise SystemExit(f"Unexpected NVIDIA runtime packages are installed: {cuda_packages}")

print(f"PyTorch: {torch.__version__}")
print(f"Sentence Transformers: {metadata.version('sentence-transformers')}")
print("Device policy: CPU only")
print("CUDA available: False")
print("NVIDIA runtime packages: none")
PY
