"""Central configuration for the ShopSmart Retail NLP pipeline."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DATA_SPLITS_DIR = PROJECT_ROOT / "data" / "splits"

MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
METRICS_DIR = OUTPUTS_DIR / "metrics"
DOCS_DIR = PROJECT_ROOT / "docs"
SUBMISSION_DIR = PROJECT_ROOT / "SUBMISSION_READY"
WEEK1_DIR = SUBMISSION_DIR / "01_Week_1_Milestone"

PRODUCTS_FILE = DATA_RAW_DIR / "aiml_shopmart_products.csv"
REVIEWS_FILE = DATA_RAW_DIR / "aiml_product_reviews.csv"
ECOMMERCE_TESTS_FILE = DATA_RAW_DIR / "aiml_ecommerce_tests.json"

CLEAN_PRODUCTS_FILE = DATA_PROCESSED_DIR / "products_clean.csv"
TRAIN_SPLIT_FILE = DATA_SPLITS_DIR / "train.csv"
VAL_SPLIT_FILE = DATA_SPLITS_DIR / "val.csv"
TEST_SPLIT_FILE = DATA_SPLITS_DIR / "test.csv"

REQUIRED_PRODUCT_COLUMNS = [
    "product_id",
    "product_title",
    "description",
    "category",
    "price_inr",
]

REQUIRED_REVIEW_COLUMNS = [
    "review_id",
    "product_id",
    "category",
    "rating",
    "review_date",
    "verified_purchase",
    "helpful_votes",
    "review_length_chars",
    "contains_image",
    "sentiment",
    "review_text",
]

RANDOM_SEED = 42

# Known catalog title variant suffixes (ordered longest-first to avoid partial stripping).
VARIANT_SUFFIXES = [
    "Value Edition",
    "Combo Pack",
    "Bundle",
    "Pro",
    "Plus",
    "Lite",
]

# Ensure key directories exist when modules import config.
for _d in (DATA_PROCESSED_DIR, DATA_SPLITS_DIR, MODELS_DIR, FIGURES_DIR, METRICS_DIR, WEEK1_DIR):
    _d.mkdir(parents=True, exist_ok=True)
