# syntax=docker/dockerfile:1

FROM python:3.10-slim-bookworm

ARG TORCH_VERSION=2.13.0

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src \
    HF_HOME=/opt/huggingface \
    HF_HUB_DISABLE_TELEMETRY=1 \
    TOKENIZERS_PARALLELISM=false

WORKDIR /app

RUN groupadd --gid 10001 api \
    && useradd --uid 10001 --gid api --create-home --shell /usr/sbin/nologin api \
    && mkdir -p "${HF_HOME}" \
    && chown api:api "${HF_HOME}"

COPY requirements-api.txt ./

# Use PyTorch's CPU-only package index so the image never pulls CUDA libraries.
RUN python -m pip install --upgrade pip \
    && python -m pip install "torch==${TORCH_VERSION}" \
        --index-url https://download.pytorch.org/whl/cpu \
    && python -m pip install -r requirements-api.txt

# Only the serving code and the small production artifacts are included.
COPY --chown=api:api src/ ./src/
COPY --chown=api:api artifacts/models/ ./artifacts/models/
COPY --chown=api:api data/processed/label_mapping.json ./data/processed/label_mapping.json
COPY --chown=api:api data/embeddings/embedding_metadata.json ./data/embeddings/embedding_metadata.json

USER api

# Cache the exact encoder revision while building. The resulting container can
# start and serve predictions without Hugging Face network access.
RUN python -c "import json; from sentence_transformers import SentenceTransformer; metadata = json.load(open('/app/data/embeddings/embedding_metadata.json', encoding='utf-8')); SentenceTransformer(metadata['model_name'], device='cpu', revision=metadata['model_revision'])"

ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

# Fail the build if the cached encoder or production artifacts cannot be loaded
# with network access disabled.
RUN python -c "from product_classifier.inference.predictor import ProductCategoryPredictor; predictor = ProductCategoryPredictor.load(); assert predictor.health()['status'] == 'ok'"

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3).read()"]

# A single worker avoids loading a separate encoder copy per process.
CMD ["uvicorn", "product_classifier.api.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
