# Product Category Classification

This project prepares product-listing text for a multiclass category classifier.
The current implementation covers exploratory analysis, conservative cleaning,
field-marked model-text construction, deterministic label encoding, and
train/validation/test splitting. It generates reusable dense embeddings with a
frozen pretrained Sentence Transformer, trains and selects a lightweight linear
classifier using validation data, freezes a validation-derived production
safeguard, and performs final test evaluation plus systematic error analysis.

## Project structure

```text
.
├── dataset/                         # Raw assignment dataset
├── data_analysis/                   # EDA report and cleaned dataset
├── data/
│   ├── processed/                   # Prepared full dataset, labels, preparation report
│   ├── splits/                      # Train, validation, and test CSV files
│   └── embeddings/                  # Aligned embedding and label NumPy arrays
├── artifacts/models/                # Selected fitted classifier and metadata
│                                      # Calibration and frozen decision policy
├── reports/
│   ├── model_selection/              # Validation comparisons and diagnostics
│   └── final_evaluation/             # Final metrics, predictions, analysis, figures
├── src/product_classifier/
│   ├── config.py                    # Central paths, columns, seed, and split fractions
│   ├── data/
│   │   ├── analysis.py              # Dataset and distribution analysis
│   │   ├── cleaning.py              # Text, category, duplicate, and conflict cleaning
│   │   ├── text.py                  # Product keys and field-marked model text
│   │   └── splitting.py             # Validation, labels, splits, and leakage checks
│   ├── embeddings/encoder.py        # Frozen CPU Sentence Transformer encoder
│   ├── modeling/
│   │   ├── training.py               # Input validation and candidate fitting
│   │   ├── evaluation.py             # Metrics and validation model selection
│   │   ├── calibration.py            # ECE, Brier error, reliability, temperature scaling
│   │   ├── uncertainty.py            # Confidence, margins, abstention policy
│   │   ├── error_analysis.py         # Confusions and systematic failure analysis
│   │   ├── reporting.py              # Analytical figures and Markdown report
│   │   └── persistence.py            # Reusable joblib model loading/saving
│   └── utils/io.py                  # Dataset discovery and JSON/file utilities
├── scripts/
│   ├── run_data_analysis.py         # Raw data → cleaned data workflow
│   ├── prepare_model_data.py        # Cleaned data → modeling splits workflow
│   ├── generate_embeddings.py       # Existing splits → normalized embeddings
│   ├── train_classifier.py           # Train embeddings → selected classifier
│   ├── evaluate_model.py              # Validation policy → final test/error analysis
│   └── install_dependencies.sh      # CPU-only PyTorch/environment setup
├── requirements.txt                 # Non-Torch Python dependencies
└── data_exploration_cleaning.py     # Backward-compatible stage-one entry point
```

Generated modeling datasets keep the original product fields and category code.
They add `label`, a deterministic consecutive model label, and `model_text`, a
natural-language representation with explicit field markers.

## Current pipeline

```text
Raw dataset
    ↓
Data analysis & cleaning
    ↓
Cleaned dataset
    ↓
Model-data preparation
    ↓
Train / validation / test datasets
    ↓
Frozen pretrained all-MiniLM-L6-v2
    ↓
CPU embedding generation
    ↓
Dense normalized embeddings
    ↓
Lightweight CPU classifier training
    ↓
Validation-based model selection
    ↓
Probability / uncertainty analysis
    ↓
Validation-derived production safeguard
    ↓
Final untouched test evaluation
    ↓
Systematic error analysis
```

The split is deterministic (`random_seed = 42`) and targets 70% training, 15%
validation, and 15% test data. Product-content keys and exact `model_text` values
are asserted not to overlap between splits. Categories too small for reliable
three-way stratification are retained in training and documented rather than
dropped.

The representation stage uses the pretrained
`sentence-transformers/all-MiniLM-L6-v2` model strictly as a frozen feature
extractor. It encodes the existing `model_text` values in their established split
order, normalizes each vector, and saves `.npy` matrices under `data/embeddings/`.
No fine-tuning, gradient updates, GPU execution, or CUDA support is included.
The supervised classifiers consume the saved features without recomputing them.

The classifier stage evaluates six Logistic Regression configurations using
`C ∈ {0.1, 1.0, 10.0}` and unweighted/balanced class weights, plus unweighted and
balanced LinearSVC baselines. All models are standard CPU-based scikit-learn
estimators fitted only on the training split. Macro F1 is the primary selection
metric because it gives equal importance to minority and dominant categories;
accuracy and Weighted F1 are secondary metrics. Logistic Regression is preferred
for a near tie because its class probabilities support later calibration and
confidence analysis.

Macro F1 is the primary aggregate metric because category support is highly
imbalanced and every category should influence evaluation equally. The selected
classifier remains fitted on training data only.

The final-evaluation stage deterministically splits validation into a temperature-
calibration subset and a threshold-selection subset. It checks native probability
calibration, evaluates a simple scalar temperature candidate, and retains
calibration only when held-out validation improvement is meaningful. It then
selects a confidence threshold and, only when validation evidence supports it, a
top-two probability-margin rule. Predictions that fail the frozen rule return
`MANUAL_REVIEW` instead of being automatically categorized.

The test CSV, embeddings, and labels are loaded only after
`artifacts/models/calibration.json` and `artifacts/models/decision_policy.json`
have been saved. Test results never change the classifier, calibration approach,
confidence threshold, or margin threshold. Reports under
`reports/final_evaluation/` include complete test predictions, per-category
performance, calibration and confidence-coverage analyses, confusion pairs,
high-confidence errors, representative review cases, six analytical figures, and
an assignment-ready Markdown report.

## CPU-only installation

Install dependencies from the project root with:

```bash
bash scripts/install_dependencies.sh
```

The installer first installs PyTorch from the official CPU wheel index, then
installs the non-Torch dependencies from `requirements.txt`, and finally rejects
CUDA-enabled Torch builds or installed NVIDIA runtime packages. `torch` is
intentionally absent from `requirements.txt` so the explicit CPU build is not
replaced by an unconstrained installation.

## Commands

Run from the project root:

```bash
python scripts/run_data_analysis.py
python scripts/prepare_model_data.py
python scripts/generate_embeddings.py
python scripts/train_classifier.py
python scripts/evaluate_model.py
```

`evaluate_model.py` uses the already-saved CPU embeddings; it does not load or
fine-tune the Sentence Transformer and does not retrain the classifier. The test
set is evaluated only after every production decision is fixed from validation.
Higher confidence/margin requirements reduce incorrect automatic categories but
increase manual-review volume; the generated threshold analysis quantifies this
coverage-versus-reliability trade-off.

Embedding artifacts are not silently overwritten. To intentionally regenerate
them, run:

```bash
python scripts/generate_embeddings.py --force
```

Use `python3` instead when the environment does not provide a `python` alias.
