"""Central project configuration for data preparation and future modeling stages."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_DIRECTORY = PROJECT_ROOT / "dataset"
DATA_ANALYSIS_DIRECTORY = PROJECT_ROOT / "data_analysis"
GENERATED_DATA_DIRECTORY = PROJECT_ROOT / "data"
PROCESSED_DATA_DIRECTORY = GENERATED_DATA_DIRECTORY / "processed"
SPLITS_DIRECTORY = GENERATED_DATA_DIRECTORY / "splits"
EMBEDDINGS_DIRECTORY = GENERATED_DATA_DIRECTORY / "embeddings"

CLEANED_DATASET_PATH = DATA_ANALYSIS_DIRECTORY / "cleaned_dataset.csv"
ANALYSIS_REPORT_PATH = DATA_ANALYSIS_DIRECTORY / "analysis.json"
MODELING_DATASET_PATH = PROCESSED_DATA_DIRECTORY / "modeling_dataset.csv"
LABEL_MAPPING_PATH = PROCESSED_DATA_DIRECTORY / "label_mapping.json"
PREPARATION_REPORT_PATH = PROCESSED_DATA_DIRECTORY / "preparation_report.json"
TRAIN_SPLIT_PATH = SPLITS_DIRECTORY / "train.csv"
VALIDATION_SPLIT_PATH = SPLITS_DIRECTORY / "validation.csv"
TEST_SPLIT_PATH = SPLITS_DIRECTORY / "test.csv"
TRAIN_EMBEDDINGS_PATH = EMBEDDINGS_DIRECTORY / "train_embeddings.npy"
VALIDATION_EMBEDDINGS_PATH = EMBEDDINGS_DIRECTORY / "validation_embeddings.npy"
TEST_EMBEDDINGS_PATH = EMBEDDINGS_DIRECTORY / "test_embeddings.npy"
TRAIN_LABELS_PATH = EMBEDDINGS_DIRECTORY / "train_labels.npy"
VALIDATION_LABELS_PATH = EMBEDDINGS_DIRECTORY / "validation_labels.npy"
TEST_LABELS_PATH = EMBEDDINGS_DIRECTORY / "test_labels.npy"
EMBEDDING_METADATA_PATH = EMBEDDINGS_DIRECTORY / "embedding_metadata.json"

TARGET_COLUMN = "category"
LABEL_COLUMN = "label"
MODEL_TEXT_COLUMN = "model_text"
BRAND_COLUMN = "brand"
PREDICTOR_TEXT_COLUMNS = (
    "product_name",
    "product_description",
    "features",
    BRAND_COLUMN,
)
MODEL_TEXT_FIELDS = (
    ("product_name", "[PRODUCT_NAME]"),
    (BRAND_COLUMN, "[BRAND]"),
    ("product_description", "[DESCRIPTION]"),
    ("features", "[FEATURES]"),
)

RANDOM_SEED = 42
TRAIN_SIZE = 0.70
VALIDATION_SIZE = 0.15
TEST_SIZE = 0.15

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DEVICE = "cpu"
EMBEDDING_BATCH_SIZE = 64
NORMALIZE_EMBEDDINGS = True
EMBEDDING_NORM_SAMPLE_SIZE = 1_024

if abs(TRAIN_SIZE + VALIDATION_SIZE + TEST_SIZE - 1.0) > 1e-12:
    raise ValueError("Train, validation, and test proportions must sum to 1.0.")
