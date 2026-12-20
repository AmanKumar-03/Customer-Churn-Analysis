"""
Customer Churn Analysis - Main Pipeline

Stages: clean, split, features, eda, train, evaluate, predict, all

Safety: clean/split/features and EDA never overwrite existing files; train.py
protects existing RF artifacts; evaluate.py validates existing reports.
"""

import argparse
import logging
import subprocess
import sys
from pathlib import Path

from src.config import PROCESSED_DATA_DIR, EDA_REPORT_DIR
from src.data.data_preprocessing import preprocess_data
from src.data.data_split import split_data
from src.features.feature_engineering import run_feature_engineering
from src.visualization.eda import run_eda
from src.models.train import train
from src.models.evaluate import main as evaluate_main

PROJECT_ROOT = Path(__file__).resolve().parent

CLEANED_DATA_PATH = PROCESSED_DATA_DIR / "cleaned_data.csv"
TRAIN_DATA_PATH = PROCESSED_DATA_DIR / "train_data.csv"
TEST_DATA_PATH = PROCESSED_DATA_DIR / "test_data.csv"
TRAIN_ENGINEERED_PATH = PROCESSED_DATA_DIR / "train_engineered.csv"
TEST_ENGINEERED_PATH = PROCESSED_DATA_DIR / "test_engineered.csv"
EDA_SUMMARY_PATH = EDA_REPORT_DIR / "dataset_summary.csv"

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def check_files(*paths):
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")


def refuse_overwrite(paths, stage):
    existing = [str(p) for p in paths if p.exists()]
    if existing:
        raise FileExistsError(
            f"\nCannot execute '{stage}'.\n"
            "Existing files were detected and will not be overwritten:\n"
            + "\n".join(existing)
            + "\n\nUse your existing files or explicitly back them up "
              "before rebuilding this stage."
        )


def print_stage(name):
    print("\n" + "=" * 70)
    print(f"  {name.upper()}")
    print("=" * 70)


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def has_eda_reports():
    return EDA_REPORT_DIR.exists() and any(EDA_REPORT_DIR.iterdir())


def run_cleaning():
    print_stage("DATA CLEANING")
    refuse_overwrite([CLEANED_DATA_PATH], "clean")
    preprocess_data()
    check_files(CLEANED_DATA_PATH)
    logger.info("Data cleaning completed successfully.")


def run_splitting():
    print_stage("DATA SPLITTING")
    check_files(CLEANED_DATA_PATH)
    refuse_overwrite([TRAIN_DATA_PATH, TEST_DATA_PATH], "split")
    split_data()
    check_files(TRAIN_DATA_PATH, TEST_DATA_PATH)
    logger.info("Data splitting completed successfully.")


def run_features():
    print_stage("FEATURE ENGINEERING")
    check_files(TRAIN_DATA_PATH, TEST_DATA_PATH)
    refuse_overwrite([TRAIN_ENGINEERED_PATH, TEST_ENGINEERED_PATH], "features")
    run_feature_engineering()
    check_files(TRAIN_ENGINEERED_PATH, TEST_ENGINEERED_PATH)
    logger.info("Feature engineering completed successfully.")


def run_eda_stage():
    print_stage("EXPLORATORY DATA ANALYSIS")
    check_files(CLEANED_DATA_PATH)
    if has_eda_reports():
        raise FileExistsError(
            "Existing EDA reports detected.\n"
            "EDA was not executed to protect existing reports.\n"
            "Review or back up the existing reports before running EDA again."
        )
    run_eda()
    check_files(EDA_SUMMARY_PATH)
    logger.info("EDA completed successfully.")


def run_training():
    print_stage("RANDOM FOREST TRAINING")
    check_files(TRAIN_ENGINEERED_PATH)
    train()  # validates existing artifacts and skips retraining if valid
    logger.info("RF training/validation stage completed.")


def run_evaluation():
    print_stage("MODEL EVALUATION")
    check_files(
        PROJECT_ROOT / "models/random_forest_pipeline.joblib",
        PROJECT_ROOT / "models/model_metadata.json",
        TEST_ENGINEERED_PATH,
    )
    evaluate_main()  # validates existing reports before re-evaluating
    logger.info("Model evaluation stage completed.")


def run_prediction(input_path, output_path=None):
    print_stage("CUSTOMER CHURN PREDICTION")
    if not input_path:
        raise ValueError("Prediction requires an input CSV file.")

    input_file = resolve(input_path)
    check_files(input_file)

    command = [sys.executable, "-m", "src.models.predict", "--input", str(input_file)]
    if output_path:
        command += ["--output", str(resolve(output_path))]

    logger.info("Running prediction module...")
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)
    logger.info("Prediction stage completed successfully.")


def run_all():
    """Build data if absent, preserve it if complete, stop if partial."""
    print_stage("CUSTOMER CHURN COMPLETE PIPELINE")

    data_files = [CLEANED_DATA_PATH, TRAIN_DATA_PATH, TEST_DATA_PATH,
                  TRAIN_ENGINEERED_PATH, TEST_ENGINEERED_PATH]
    existing = [p.exists() for p in data_files]

    if all(existing):
        logger.info("Existing cleaned, split and engineered datasets detected.")
        logger.info("Preserving existing datasets. No data rebuild performed.")
    elif not any(existing):
        logger.info("No processed datasets detected. Building data pipeline.")
        run_cleaning()
        run_splitting()
        run_features()
    else:
        missing = [str(p) for p, e in zip(data_files, existing) if not e]
        raise FileExistsError(
            "Partial processed-data state detected.\n"
            "The pipeline stopped to prevent accidental overwriting.\n"
            "Missing files:\n" + "\n".join(missing)
        )

    if has_eda_reports():
        logger.info("Existing EDA reports detected. Preserving them.")
    else:
        run_eda_stage()

    run_training()
    run_evaluation()

    print_stage("PIPELINE COMPLETED")
    print("Data files: preserved or prepared")
    print("EDA: completed or existing reports preserved")
    print("RF: trained or existing model validated")
    print("Evaluation: completed or existing reports validated")
    print("\nPrediction can be run separately with --step predict.")


STEPS = {
    "clean": run_cleaning,
    "split": run_splitting,
    "features": run_features,
    "eda": run_eda_stage,
    "train": run_training,
    "evaluate": run_evaluation,
    "all": run_all,
}


def main():
    parser = argparse.ArgumentParser(description="IBM Telco Customer Churn Analysis Pipeline")
    parser.add_argument("--step", choices=[*STEPS, "predict"], default="all",
                        help="Pipeline stage to execute.")
    parser.add_argument("--input", help="Input CSV path for customer churn prediction.")
    parser.add_argument("--output", help="Optional output CSV path for predictions.")
    args = parser.parse_args()

    try:
        if args.step == "predict":
            run_prediction(args.input, args.output)
        else:
            if args.step == "all" and (args.input or args.output):
                parser.error("--input and --output are only supported with --step predict.")
            STEPS[args.step]()
    except Exception:
        logger.exception("Pipeline execution failed.")
        raise


if __name__ == "__main__":
    main()