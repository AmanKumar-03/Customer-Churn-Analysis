import logging
import pandas as pd
from src.config import RAW_DATA_PATH, PROCESSED_DATA_DIR, TARGET_COLUMN, ID_COLUMN

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

CLEANED_DATA_PATH = PROCESSED_DATA_DIR / "cleaned_data.csv"


def preprocess_data():
    """Load, validate, clean, and save the customer churn dataset."""
    logger.info("Loading raw dataset...")
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(f"Raw dataset not found: {RAW_DATA_PATH}")

    df = pd.read_csv(RAW_DATA_PATH)
    shape = df.shape
    logger.info("Original dataset shape: %s", shape)

    missing = [c for c in (ID_COLUMN, TARGET_COLUMN, "TotalCharges") if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if df[ID_COLUMN].isna().any():
        raise ValueError("Missing customer IDs detected.")
    if df[ID_COLUMN].duplicated().any():
        raise ValueError("Duplicate customer IDs detected.")

    if not set(df[TARGET_COLUMN].dropna().unique()) <= {"Yes", "No"}:
        raise ValueError("Unexpected churn target labels detected.")
    if df[TARGET_COLUMN].isna().any():
        raise ValueError("Missing target values detected.")

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    bad = df["TotalCharges"].isna()
    logger.info("Invalid TotalCharges values before correction: %d", bad.sum())

    # Blank TotalCharges belong to zero-tenure customers
    if (df.loc[bad, "tenure"] != 0).any():
        raise ValueError("Invalid TotalCharges found for customers with non-zero tenure.")
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)

    if (n := df.isna().sum().sum()) > 0:
        logger.warning("Remaining missing values: %d", n)
    if df.shape != shape:
        raise ValueError("Dataset shape changed unexpectedly.")

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEANED_DATA_PATH, index=False)

    logger.info("Cleaned dataset saved: %s", CLEANED_DATA_PATH)
    logger.info("Final dataset shape: %s", df.shape)
    logger.info("Churn distribution:\n%s", df[TARGET_COLUMN].value_counts().to_string())
    return df


if __name__ == "__main__":
    preprocess_data()