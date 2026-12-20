from pathlib import Path

# Project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Data paths
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Customer-Churn.csv"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

# Model paths
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "random_forest_pipeline.joblib"
MODEL_METADATA_PATH = MODEL_DIR / "model_metadata.json"

# Report paths
EDA_REPORT_DIR = PROJECT_ROOT / "reports" / "eda"
EVALUATION_REPORT_DIR = PROJECT_ROOT / "reports" / "model_evaluation"

# Target and identifier
TARGET_COLUMN = "Churn"
ID_COLUMN = "customerID"

# Reproducibility
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# Random Forest configuration
N_ESTIMATORS = 500
CLASS_WEIGHT = "balanced"

# Threshold selection
DEFAULT_THRESHOLD = 0.50

# Create required output directories
for directory in [
    PROCESSED_DATA_DIR,
    MODEL_DIR,
    EDA_REPORT_DIR,
    EVALUATION_REPORT_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = ROOT / "data/raw/Customer-Churn.csv"
PROCESSED_DATA_DIR = ROOT / "data/processed"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "random_forest_pipeline.joblib"
MODEL_METADATA_PATH = MODEL_DIR / "model_metadata.json"
EDA_REPORT_DIR = ROOT / "reports/eda"
EVALUATION_REPORT_DIR = ROOT / "reports/model_evaluation"

TARGET_COLUMN, ID_COLUMN = "Churn", "customerID"
RANDOM_STATE, TEST_SIZE, CV_FOLDS = 42, 0.20, 5
N_ESTIMATORS, CLASS_WEIGHT = 500, "balanced"
DEFAULT_THRESHOLD = 0.50

for d in (PROCESSED_DATA_DIR, MODEL_DIR, EDA_REPORT_DIR, EVALUATION_REPORT_DIR):
    d.mkdir(parents=True, exist_ok=True)