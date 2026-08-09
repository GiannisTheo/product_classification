# Product Category Classification

This project prepares product-listing text for a multiclass category classifier.
The current implementation covers exploratory analysis, conservative cleaning,
field-marked model-text construction, deterministic label encoding, and
train/validation/test splitting. Embeddings and classifier training are not yet
implemented.

## Project structure

```text
.
├── dataset/                         # Raw assignment dataset
├── data_analysis/                   # EDA report and cleaned dataset
├── data/
│   ├── processed/                   # Prepared full dataset, labels, preparation report
│   └── splits/                      # Train, validation, and test CSV files
├── src/product_classifier/
│   ├── config.py                    # Central paths, columns, seed, and split fractions
│   ├── data/
│   │   ├── analysis.py              # Dataset and distribution analysis
│   │   ├── cleaning.py              # Text, category, duplicate, and conflict cleaning
│   │   ├── text.py                  # Product keys and field-marked model text
│   │   └── splitting.py             # Validation, labels, splits, and leakage checks
│   └── utils/io.py                  # Dataset discovery and JSON/file utilities
├── scripts/
│   ├── run_data_analysis.py         # Raw data → cleaned data workflow
│   └── prepare_model_data.py        # Cleaned data → modeling splits workflow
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
```

The split is deterministic (`random_seed = 42`) and targets 70% training, 15%
validation, and 15% test data. Product-content keys and exact `model_text` values
are asserted not to overlap between splits. Categories too small for reliable
three-way stratification are retained in training and documented rather than
dropped.

## Commands

Run from the project root:

```bash
python scripts/run_data_analysis.py
python scripts/prepare_model_data.py
```

Use `python3` instead when the environment does not provide a `python` alias.
