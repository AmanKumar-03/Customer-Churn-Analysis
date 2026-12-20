import logging
import pandas as pd
from src.config import PROCESSED_DATA_DIR, ID_COLUMN, TARGET_COLUMN

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

TRAIN_PATH = PROCESSED_DATA_DIR / "train_data.csv"
TEST_PATH = PROCESSED_DATA_DIR / "test_data.csv"
TRAIN_OUTPUT = PROCESSED_DATA_DIR / "train_engineered.csv"
TEST_OUTPUT = PROCESSED_DATA_DIR / "test_engineered.csv"

SERVICE_COLUMNS = ["PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
                   "OnlineBackup", "DeviceProtection", "TechSupport",
                   "StreamingTV", "StreamingMovies"]
PROTECTION_COLUMNS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection"]
REQUIRED_COLUMNS = [ID_COLUMN, TARGET_COLUMN, "tenure", "Contract", "PaymentMethod",
                    "MonthlyCharges", *SERVICE_COLUMNS]
NEW_FEATURES = ["TenureGroup", "ContractRisk", "TotalServices", "ProtectionServiceCount",
                "PaymentRisk", "MonthlyChargePerService", "IsNewCustomer",
                "FiberMonthToMonth", "HasAutomaticPayment"]


def add_features(df):
    """Create deterministic customer features without using the target."""
    df = df.copy()
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    month_to_month = df["Contract"] == "Month-to-month"

    df["TenureGroup"] = pd.cut(
        df["tenure"], bins=[-1, 12, 24, 48, 72],
        labels=["0-12", "13-24", "25-48", "49-72"],
    ).astype("object")
    df["ContractRisk"] = month_to_month.astype(int)

    # InternetService counts as subscribed unless "No"; every other service must be "Yes"
    df["TotalServices"] = sum(
        ((df[c] != "No") if c == "InternetService" else (df[c] == "Yes")).astype(int)
        for c in SERVICE_COLUMNS
    )
    df["ProtectionServiceCount"] = sum((df[c] == "Yes").astype(int) for c in PROTECTION_COLUMNS)
    df["PaymentRisk"] = (df["PaymentMethod"] == "Electronic check").astype(int)
    df["MonthlyChargePerService"] = df["MonthlyCharges"] / df["TotalServices"].clip(lower=1)
    df["IsNewCustomer"] = (df["tenure"] <= 12).astype(int)
    df["FiberMonthToMonth"] = ((df["InternetService"] == "Fiber optic") & month_to_month).astype(int)
    df["HasAutomaticPayment"] = df["PaymentMethod"].isin(
        ["Bank transfer (automatic)", "Credit card (automatic)"]).astype(int)
    return df


def process_split(input_path, output_path, split_name):
    """Load, engineer, validate and save one dataset split."""
    if not input_path.exists():
        raise FileNotFoundError(f"{split_name} dataset not found: {input_path}")

    df = pd.read_csv(input_path)
    out = add_features(df)

    if len(out) != len(df):
        raise ValueError(f"{split_name} row count changed unexpectedly.")
    if set(out[ID_COLUMN]) != set(df[ID_COLUMN]):
        raise ValueError(f"{split_name} customer IDs changed unexpectedly.")
    if not out[TARGET_COLUMN].equals(df[TARGET_COLUMN]):
        raise ValueError(f"{split_name} target was modified.")

    out.to_csv(output_path, index=False)
    logger.info("%s engineered dataset saved: %s", split_name, output_path)
    return out


def run_feature_engineering():
    """Apply identical feature engineering to train and test splits."""
    logger.info("Starting feature engineering...")
    train_df = process_split(TRAIN_PATH, TRAIN_OUTPUT, "Training")
    test_df = process_split(TEST_PATH, TEST_OUTPUT, "Testing")

    print("\n===== FEATURE ENGINEERING SUMMARY =====")
    print("Training shape:", train_df.shape)
    print("Testing shape:", test_df.shape)

    print("\nNew features:")
    for feature in NEW_FEATURES:
        print(f"{feature}: {train_df[feature].dtype}")

    for name, part in (("Training", train_df), ("Testing", test_df)):
        print(f"\n{name} target distribution:")
        print(part[TARGET_COLUMN].value_counts())

    logger.info("Feature engineering completed successfully.")


if __name__ == "__main__":
    run_feature_engineering()