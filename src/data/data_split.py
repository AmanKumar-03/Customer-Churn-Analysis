import logging
import pandas as pd
from sklearn.model_selection import train_test_split
from src.config import PROCESSED_DATA_DIR, RANDOM_STATE, TEST_SIZE, TARGET_COLUMN, ID_COLUMN

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

CLEANED_DATA_PATH = PROCESSED_DATA_DIR / "cleaned_data.csv"
TRAIN_DATA_PATH = PROCESSED_DATA_DIR / "train_data.csv"
TEST_DATA_PATH = PROCESSED_DATA_DIR / "test_data.csv"


def split_data():
    """Create and save reproducible stratified train/test datasets."""
    if not CLEANED_DATA_PATH.exists():
        raise FileNotFoundError(f"Cleaned dataset not found: {CLEANED_DATA_PATH}")

    logger.info("Loading cleaned dataset...")
    df = pd.read_csv(CLEANED_DATA_PATH)

    for col, label in ((TARGET_COLUMN, "Target"), (ID_COLUMN, "ID")):
        if col not in df.columns:
            raise ValueError(f"{label} column '{col}' not found.")
    if df[TARGET_COLUMN].isna().any():
        raise ValueError("Missing target values detected.")

    # Splitting the full frame keeps the original column order and the target attached
    train_df, test_df = train_test_split(
        df, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=df[TARGET_COLUMN]
    )

    train_df.to_csv(TRAIN_DATA_PATH, index=False)
    test_df.to_csv(TEST_DATA_PATH, index=False)

    if set(train_df[ID_COLUMN]) & set(test_df[ID_COLUMN]):
        raise ValueError("Customer ID overlap detected between train and test.")
    if len(train_df) + len(test_df) != len(df):
        raise ValueError("Train/test row counts do not match original dataset.")

    logger.info("Train dataset shape: %s", train_df.shape)
    logger.info("Test dataset shape: %s", test_df.shape)

    print("\n===== TRAIN / TEST SPLIT SUMMARY =====")
    print(f"Original rows: {len(df)}")
    print(f"Training rows: {len(train_df)}")
    print(f"Testing rows: {len(test_df)}")
    for name, part in (("Training", train_df), ("Testing", test_df)):
        print(f"\n{name} target distribution:")
        print(part[TARGET_COLUMN].value_counts())
    for name, part in (("Training", train_df), ("Testing", test_df)):
        print(f"\n{name} churn proportions:")
        print(part[TARGET_COLUMN].value_counts(normalize=True).round(4))

    logger.info("Train/test split completed successfully.")
    return train_df, test_df


if __name__ == "__main__":
    split_data()