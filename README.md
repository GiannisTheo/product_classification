# Product Category Classification

## Overview

This repository implements the assignment's complete product-category prediction
workflow: data-quality analysis, conservative cleaning, leakage-safe splitting,
CPU-only feature extraction, validation-based classifier selection, final test
evaluation, uncertainty safeguards, error analysis, and a FastAPI serving layer.

The final model achieved **0.9772 Macro F1** on the untouched 15,168-product test
set. A validation-selected abstention policy automatically categorizes **93.37%**
of test products at **99.10% accepted-prediction accuracy** and sends the remaining
**6.63%** to manual review.

The main analytical deliverable is
[`reports/final_evaluation/analysis_report.md`](reports/final_evaluation/analysis_report.md).

## Approach

```text
product name + description + features + brand
                         ↓
             field-marked natural text
                         ↓
 pretrained sentence-transformers/all-MiniLM-L6-v2
              (frozen CPU feature extractor)
                         ↓
          normalized 384-dimensional embedding
                         ↓
       multiclass scikit-learn Logistic Regression
                         ↓
          category probabilities + top-two margin
                         ↓
              AUTO_ACCEPT / MANUAL_REVIEW
```

The Transformer is pretrained and is never fine-tuned. Its parameters remain
frozen, embeddings are generated once offline, and all classifier experiments
reuse those arrays. This transfer-learning design provides useful semantic
features, inexpensive downstream experiments, deterministic CPU training, native
probabilities, and a simple deployment path. The trade-off is that the encoder
cannot adapt as strongly to this product taxonomy as a task-specific fine-tuned
model.

## Architecture

```text
Raw CSV → EDA/cleaning → prepared text/labels → 70/15/15 splits
                                                     ↓
                                  frozen MiniLM CPU embeddings
                                                     ↓
                                  validation-selected classifier
                                                     ↓
                         calibration check + abstention policy
                                                     ↓
                                  untouched test evaluation
                                                     ↓
                             reusable predictor → FastAPI
```

Training and serving share the same `build_product_text`, artifact loader,
calibration function, probability diagnostics, and decision-policy function.
The API loads the classifier, metadata, frozen encoder, and policy once during
application startup.

## Project structure

```text
.
├── dataset/                         # Raw assignment CSV
├── data_analysis/                   # EDA/cleaning evidence and cleaned CSV
├── data/
│   ├── processed/                   # Modeling dataset, label map, preparation report
│   ├── splits/                      # Deterministic train/validation/test CSVs
│   └── embeddings/                  # Aligned frozen embeddings and metadata
├── artifacts/models/                # Classifier, calibration, and decision policy
├── reports/
│   ├── model_selection/             # Validation experiment evidence
│   └── final_evaluation/             # Metrics, errors, figures, analytical report
├── src/product_classifier/
│   ├── data/                        # Analysis, cleaning, text, splitting
│   ├── embeddings/                  # Frozen CPU encoder
│   ├── modeling/                    # Training, evaluation, calibration, diagnosis
│   ├── inference/                   # Artifact-backed reusable predictor and schemas
│   ├── api/                         # FastAPI application
│   ├── utils/                       # Shared I/O and path helpers
│   └── config.py                    # Central paths and frozen configuration
├── scripts/                         # Thin stage runners and API launcher
├── tests/                           # Core contracts and offline/online consistency
├── Dockerfile                       # Self-contained CPU inference API image
├── compose.yaml                     # Local container runner
├── requirements-api.txt             # Pinned serving-only dependencies
├── requirements.txt                 # Non-Torch dependencies
└── README.md
```

Generated evidence is intentionally versioned; model artifacts and final reports
are not ignored.

## Data pipeline

The raw dataset has 107,841 rows, four text predictors, ten integer category
codes, and no missing targets. Product descriptions are absent in 33.18% of raw
rows. Missing optional text becomes an empty string; case and punctuation are
preserved. Duplicate-key normalization is separate from model text and therefore
does not lowercase the encoder input.

Cleaning removes 6,638 exact duplicate rows. Ten product-content groups have
conflicting labels: six are resolved by strict majority using original record
multiplicity and four tied groups are removed as ambiguous. Another 64 duplicate
product records are removed, leaving 101,125 unique cleaned products. No category
is dropped. Support remains highly imbalanced: category 5 contains 65,991 rows,
while category 7 contains 269.

The deterministic seed-42 split contains 70,789 training rows, 15,168 validation
rows, and 15,168 test rows. Automated checks confirm zero normalized
product-content-key overlap and zero exact `model_text` overlap for every pair of
splits.

## Modeling approach and selection

Aggressive NLP preprocessing was deliberately avoided: there is no stemming,
stop-word removal, lowercasing, lemmatization, or TF-IDF transformation. Explicit
field markers preserve which text came from the name, brand, description, and
features fields.

Eight CPU scikit-learn candidates compared Logistic Regression at three `C`
values with and without balanced class weights, plus unweighted and balanced
LinearSVC. Macro F1 was the primary selection metric because all categories should
contribute equally despite the 245:1 support imbalance.

| Candidate | Class weight | Validation Macro F1 | Validation accuracy |
|---|---|---:|---:|
| Logistic Regression, C=10 | None | **0.9785** | **0.9780** |
| LinearSVC, C=1 | None | 0.9776 | 0.9759 |
| LinearSVC, C=1 | Balanced | 0.9772 | 0.9764 |
| Logistic Regression, C=10 | Balanced | 0.9753 | 0.9713 |

The selected model is unweighted L2 Logistic Regression with `C=10`. It had the
best validation Macro F1 and supplies native multiclass probabilities for the
production safeguard. Training uses only the training split; model selection,
the calibration decision, and safeguard selection use validation only.

## Production safeguard

Native probabilities were retained: held-out validation ECE was 0.00869, and a
candidate scalar temperature did not meet the predefined meaningful-improvement
criteria. The deployed temperature is therefore 1.0.

The frozen policy returns `AUTO_ACCEPT` only when:

- top probability is at least **0.81**, and
- the top-two probability margin is at least **0.76**.

Otherwise it returns `MANUAL_REVIEW`, leaves `predicted_category` null, and exposes
the model output separately as `suggested_category`. Both thresholds were selected
on validation and saved before test data was loaded.

| Test operating point | Result |
|---|---:|
| Coverage / automatic assignments | 93.37% (14,162) |
| Manual-review rate | 6.63% (1,006) |
| Accepted-prediction accuracy | 99.10% |
| Incorrect automatic assignments | 127 (0.90% of accepted products) |

Higher thresholds improve reliability at the cost of automation; lower thresholds
reduce review volume but accept more incorrect categories. The safeguard reduces
risk but does not guarantee correctness—127 high-confidence errors still pass both
gates.

## Final results

| Metric | Untouched test result |
|---|---:|
| Accuracy | 0.976991 |
| Macro precision | 0.982256 |
| Macro recall | 0.972723 |
| Macro F1 | **0.977176** |
| Weighted F1 | 0.976845 |

Category-level performance ranges from F1 0.9211 for category 7 to 0.9953 for
category 9. The dominant error boundary is category 5 versus 1049; full evidence,
representative listings, all three systematic failure modes, and targeted
interventions are in the analytical report.

## Running the project

Run all commands from the repository root with Python 3.10 or newer.

### 1. Environment setup

```bash
python3 -m venv .venv
source .venv/bin/activate
bash scripts/install_dependencies.sh
```

The installer obtains PyTorch from the official CPU wheel index and rejects CUDA
builds and NVIDIA runtime packages. `torch` is intentionally absent from
`requirements.txt`. The first encoder use requires network access to download the
exact revision recorded in `embedding_metadata.json`; later runs use the local
Hugging Face cache.

### 2. Reproduce each stage

```bash
python3 scripts/run_data_analysis.py
python3 scripts/prepare_model_data.py
python3 scripts/generate_embeddings.py
python3 scripts/train_classifier.py
python3 scripts/evaluate_model.py
```

Existing embedding artifacts are protected from accidental overwrite because CPU
encoding takes about 54 minutes on the recorded machine. The normal generation
command exits safely when they exist; use `--force` only when intentional
regeneration is required. Training and final evaluation likewise are unnecessary
when reviewing the submitted frozen artifacts.

### 3. Run tests

```bash
pytest -q
```

Tests force Hugging Face offline mode and use the locally cached, revision-pinned
encoder. Cache the model once before running them in a new environment; tests do
not access the internet themselves.

### 4. Run the API

```bash
python3 scripts/run_api.py
```

Startup validates the full artifact contract and loads the encoder on CPU. The
development service listens at `http://127.0.0.1:8000`; interactive OpenAPI docs
are at `http://127.0.0.1:8000/docs`.

### 5. Run the API with Docker

Build and run the CPU-only inference image from the repository root:

```bash
docker build -t product-classifier-api .
docker run --rm --init -p 8000:8000 product-classifier-api
```

Alternatively, use Compose:

```bash
docker compose up --build
```

The build downloads and caches the exact encoder revision recorded in the model
metadata. The running container uses Hugging Face offline mode, includes only the
serving code and required production artifacts, runs as an unprivileged user, and
exposes the API at `http://127.0.0.1:8000`. Set `API_PORT` before the Compose
command to use a different host port, for example `API_PORT=8080 docker compose up`.

## API usage

Readiness and safe model metadata:

```bash
curl -sS http://127.0.0.1:8000/health
curl -sS http://127.0.0.1:8000/model-info
```

Predict one product:

```bash
curl -sS -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{
    "product_name": "Northstar Trail Running Shirt",
    "product_description": "Lightweight breathable performance shirt for adults.",
    "features": "Quick-dry fabric, reflective trim, short sleeves",
    "brand": "Northstar"
  }'
```

Responses are indented JSON for readable terminal output. A bounded batch endpoint
is also available at `POST /predict/batch` with `{"products": [...]}` (maximum 64
products). Category values are original category IDs, not internal consecutive
labels.

## Key design decisions

- CPU-only, frozen `all-MiniLM-L6-v2`; no Transformer training or CUDA path.
- Reusable saved embeddings make linear classifier comparison fast and auditable.
- Macro F1 drives selection; accuracy alone would overrepresent category 5.
- Native Logistic Regression probabilities support calibration diagnostics and
  abstention.
- The test set is final evaluation only. It never selects models, calibration, or
  thresholds.
- Artifact metadata, encoder revision, class order, label-map reversibility,
  dimensions, CPU policy, and safeguard settings fail fast at service startup.
- The Docker image caches the revision-pinned encoder at build time and serves in
  offline mode as a non-root user with one model-loading worker.

## Limitations

- Category codes have no supplied human-readable taxonomy definitions.
- The frozen encoder cannot learn taxonomy-specific representations and truncates
  very long listings at its 256-token maximum.
- Severe class imbalance and 40–50 test examples for the rarest categories limit
  precision of category-specific estimates.
- Missing descriptions, noisy HTML/boilerplate, and ambiguous gender-coded apparel
  boundaries drive recurring errors.
- CPU encoding dominates latency, and the development API is not a high-throughput
  deployment.
- Global confidence and margin gates cannot detect every confident taxonomy or
  labeling error; manual review and production monitoring remain necessary.
