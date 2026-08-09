"""Central project configuration for data preparation and future modeling stages."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_DIRECTORY = PROJECT_ROOT / "dataset"
DATA_ANALYSIS_DIRECTORY = PROJECT_ROOT / "data_analysis"
GENERATED_DATA_DIRECTORY = PROJECT_ROOT / "data"
PROCESSED_DATA_DIRECTORY = GENERATED_DATA_DIRECTORY / "processed"
SPLITS_DIRECTORY = GENERATED_DATA_DIRECTORY / "splits"

CLEANED_DATASET_PATH = DATA_ANALYSIS_DIRECTORY / "cleaned_dataset.csv"
ANALYSIS_REPORT_PATH = DATA_ANALYSIS_DIRECTORY / "analysis.json"
MODELING_DATASET_PATH = PROCESSED_DATA_DIRECTORY / "modeling_dataset.csv"
LABEL_MAPPING_PATH = PROCESSED_DATA_DIRECTORY / "label_mapping.json"
PREPARATION_REPORT_PATH = PROCESSED_DATA_DIRECTORY / "preparation_report.json"
TRAIN_SPLIT_PATH = SPLITS_DIRECTORY / "train.csv"
VALIDATION_SPLIT_PATH = SPLITS_DIRECTORY / "validation.csv"
TEST_SPLIT_PATH = SPLITS_DIRECTORY / "test.csv"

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

if abs(TRAIN_SIZE + VALIDATION_SIZE + TEST_SIZE - 1.0) > 1e-12:
    raise ValueError("Train, validation, and test proportions must sum to 1.0.")
