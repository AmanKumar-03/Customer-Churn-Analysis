import argparse
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "models/random_forest_pipeline.joblib"
METADATA_PATH = ROOT / "models/model_metadata.json"
DEFAULT_OUTPUT_PATH = ROOT / "reports/predictions/customer_churn_predictions.csv"

EXPECTED_MODEL_NAME = "Random Forest"
EXPECTED_FEATURE_COUNT = 28
THRESHOLD_KEYS = ["threshold", "selected_threshold", "optimal_threshold",
                  "best_threshold", "decision_threshold", "threshold_value"]

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def banner(title):
    logger.info("=" * 65)
    logger.info(title)
    logger.info("=" * 65)


def load_model_and_metadata():
    for path, label in ((MODEL_PATH, "Model file"), (METADATA_PATH, "Model metadata")):
        if not path.exists():
            raise FileNotFoundError(f"{label} not found: {path}")

    logger.info("Loading RF model...")
    model = joblib.load(MODEL_PATH)
    logger.info("Loading model metadata...")
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))

    if metadata.get("model_name") != EXPECTED_MODEL_NAME:
        raise ValueError("Loaded model metadata does not identify RF.")
    return model, metadata


def get_saved_threshold(metadata):
    policy = metadata.get("threshold_policy", {})
    if not isinstance(policy, dict):
        raise ValueError("Invalid threshold_policy in metadata.")
    for source in (policy, metadata):
        for key in THRESHOLD_KEYS:
            if key in source:
                t = float(source[key])
                if not 0 < t < 1:
                    raise ValueError(f"Invalid threshold: {t}")
                return t
    raise KeyError("No valid saved threshold found in metadata.")


def validate_input_features(data, model, metadata):
    feats = metadata.get("features")
    if not isinstance(feats, list) or not feats:
        raise ValueError("Metadata does not contain a valid feature list.")
    if len(feats) != len(set(feats)):
        raise ValueError("Duplicate feature names found in metadata.")
    if len(feats) != EXPECTED_FEATURE_COUNT:
        raise ValueError(f"Expected {EXPECTED_FEATURE_COUNT} features, found {len(feats)}.")

    missing = [f for f in feats if f not in data.columns]
    if missing:
        raise ValueError(f"Input CSV is missing features: {missing}")
    if hasattr(model, "feature_names_in_") and list(model.feature_names_in_) != feats:
        raise ValueError("Model feature order does not match metadata.")

    X = data[feats].copy()  # exact training feature order
    if X.empty:
        raise ValueError("Input CSV contains no customer records.")
    return X


def generate_predictions(model, X, threshold):
    if not hasattr(model, "predict_proba"):
        raise AttributeError("Model does not support probability predictions.")

    prob = model.predict_proba(X)[:, 1]
    if not np.isfinite(prob).all():
        raise ValueError("Model generated invalid probabilities.")
    if ((prob < 0) | (prob > 1)).any():
        raise ValueError("Predicted probabilities are outside [0, 1].")

    binary = (prob >= threshold).astype(int)
    return pd.DataFrame({
        "churn_probability": prob,
        "predicted_churn_binary": binary,
        "predicted_churn": np.where(binary == 1, "Yes", "No"),
        "decision_threshold": threshold,
    })


def save_predictions(results, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        raise FileExistsError(f"Prediction output already exists: {output_path}\n"
                              "Choose a different output filename.")
    results.to_csv(output_path, index=False)
    logger.info("Predictions saved successfully: %s", output_path)


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def main():
    parser = argparse.ArgumentParser(description="RF Customer Churn Prediction")
    parser.add_argument("--input", required=True,
                        help="Path to CSV containing the 28 engineered features.")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT_PATH),
                        help="Path where prediction results will be saved.")
    args = parser.parse_args()

    input_path, output_path = resolve(args.input), resolve(args.output)

    banner("RF CUSTOMER CHURN PREDICTION")
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    model, metadata = load_model_and_metadata()
    threshold = get_saved_threshold(metadata)
    logger.info("Loaded saved classification threshold: %.2f", threshold)

    logger.info("Loading customer data: %s", input_path)
    data = pd.read_csv(input_path)
    logger.info("Input customer rows: %s", len(data))

    X = validate_input_features(data, model, metadata)
    logger.info("Validated model features: %s", X.shape[1])

    results = generate_predictions(model, X, threshold)
    if "customerID" in data.columns:
        results.insert(0, "customerID", data["customerID"].to_numpy())

    save_predictions(results, output_path)

    total = len(results)
    churn = int((results["predicted_churn"] == "Yes").sum())

    banner("PREDICTION SUMMARY")
    logger.info("Total customers: %s", total)
    logger.info("Predicted churn: %s", churn)
    logger.info("Predicted retention: %s", total - churn)
    logger.info("Predicted churn rate: %.2f%%", churn / total * 100)
    logger.info("Prediction threshold: %.2f", threshold)
    logger.info("Output file: %s", output_path)
    logger.info("Prediction completed successfully.")


if __name__ == "__main__":
    main()