import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "models/random_forest_pipeline.joblib"
METADATA_PATH = ROOT / "models/model_metadata.json"
TEST_PATH = ROOT / "data/processed/test_engineered.csv"
REPORT_DIR = ROOT / "reports/model_evaluation/rf_test"
PREDICTIONS_PATH = REPORT_DIR / "test_predictions.csv"
SUMMARY_PATH = REPORT_DIR / "test_evaluation_summary.json"

EXPECTED_MODEL_NAME = "Random Forest"
EXPECTED_THRESHOLD = 0.47
EXPECTED_TEST_ROWS = 1409
EXPECTED_FEATURE_COUNT = 28
THRESHOLD_KEYS = ["threshold", "selected_threshold", "optimal_threshold",
                  "best_threshold", "decision_threshold", "threshold_value"]

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def banner(title):
    logger.info("=" * 65)
    logger.info(title)
    logger.info("=" * 65)


def check_probs(p, label):
    if not np.isfinite(p).all():
        raise ValueError(f"{label} contain invalid values.")
    if ((p < 0) | (p > 1)).any():
        raise ValueError(f"{label} must be between 0 and 1.")


def scores(y, pred, prob):
    """Threshold-based and probability-based metrics."""
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, prob)),
        "average_precision": float(average_precision_score(y, prob)),
    }


def get_saved_threshold(metadata):
    """Load the threshold selected on training OOF predictions (never tuned on test data)."""
    policy = metadata.get("threshold_policy", {})
    if not isinstance(policy, dict):
        raise ValueError("Invalid metadata: threshold_policy must be a dictionary.")
    for label, source in (("threshold_policy", policy), ("metadata", metadata)):
        for key in THRESHOLD_KEYS:
            if key in source:
                t = float(source[key])
                if not 0 < t < 1:
                    raise ValueError(f"Invalid saved threshold: {t}")
                logger.info("Threshold loaded from %s.%s", label, key)
                return t
    raise KeyError("No valid saved threshold found in model metadata.")


def load_target(test):
    if "Churn_Binary" in test.columns:
        y = pd.to_numeric(test["Churn_Binary"], errors="coerce")
    elif "Churn" in test.columns:
        y = test["Churn"].map({"No": 0, "Yes": 1, 0: 0, 1: 1})
    else:
        raise ValueError("Test data must contain Churn or Churn_Binary.")
    if y.isna().any():
        raise ValueError("Test target contains missing or invalid values.")
    y = y.astype(int)
    if set(y.unique()) != {0, 1}:
        raise ValueError("Test target must contain both classes: 0 and 1.")
    return y


def validate_features(model, metadata, test):
    if "features" not in metadata:
        raise KeyError("Metadata does not contain the 'features' key.")
    feats = metadata["features"]
    if not isinstance(feats, list) or not feats:
        raise ValueError("Metadata features must be a non-empty list.")
    if len(feats) != len(set(feats)):
        raise ValueError("Duplicate feature names found in metadata.")
    if len(feats) != EXPECTED_FEATURE_COUNT:
        raise ValueError(f"Expected {EXPECTED_FEATURE_COUNT} features, found {len(feats)}.")
    missing = [c for c in feats if c not in test.columns]
    if missing:
        raise ValueError(f"Test data is missing features: {missing}")
    if hasattr(model, "feature_names_in_") and list(model.feature_names_in_) != feats:
        raise ValueError("Model feature names/order do not match metadata.")
    return test[feats].copy()


def evaluate_model(model, X, y, threshold):
    if not hasattr(model, "predict_proba"):
        raise AttributeError("Loaded model does not support predict_proba.")
    if not np.array_equal(np.asarray(model.classes_), np.array([0, 1])):
        raise ValueError(f"Unexpected model classes: {model.classes_}")

    prob = model.predict_proba(X)[:, 1]
    check_probs(prob, "Prediction probabilities")
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()

    metrics = {
        "model": EXPECTED_MODEL_NAME,
        **scores(y, pred, prob),
        "threshold": float(threshold),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "test_rows": int(len(X)),
        "test_data_used_for_threshold_selection": False,
    }
    df = pd.DataFrame({
        "actual_churn": y.to_numpy(),
        "churn_probability": prob,
        "predicted_churn": pred,
        "threshold": float(threshold),
    })
    return metrics, df, pred


def validate_existing_reports():
    pred_exists, summary_exists = PREDICTIONS_PATH.exists(), SUMMARY_PATH.exists()
    if not pred_exists and not summary_exists:
        return False

    logger.info("Existing RF evaluation reports detected.")
    if not (pred_exists and summary_exists):
        raise FileExistsError("Incomplete RF evaluation report set. "
                              "One report is missing. No files were modified.")

    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    pred = pd.read_csv(PREDICTIONS_PATH)

    if not {"actual_churn", "churn_probability", "predicted_churn", "threshold"} <= set(pred.columns):
        raise ValueError("Existing prediction report has missing columns.")

    prob = pred["churn_probability"].to_numpy(dtype=float)
    checks = [
        (summary.get("model") != EXPECTED_MODEL_NAME, "Existing evaluation model name mismatch."),
        (not np.isclose(float(summary.get("threshold", -1)), EXPECTED_THRESHOLD),
         "Existing evaluation threshold mismatch."),
        (len(pred) != EXPECTED_TEST_ROWS, "Existing prediction report has unexpected row count."),
        (summary.get("test_rows") != EXPECTED_TEST_ROWS, "Existing summary has unexpected test row count."),
        (not np.allclose(pred["threshold"].to_numpy(dtype=float), EXPECTED_THRESHOLD),
         "Prediction report contains inconsistent thresholds."),
        (not pred["actual_churn"].isin([0, 1]).all(), "Invalid actual target values in prediction report."),
        (not pred["predicted_churn"].isin([0, 1]).all(), "Invalid predicted target values in prediction report."),
        (summary.get("test_data_used_for_threshold_selection") is not False,
         "Existing summary does not confirm independent threshold selection."),
    ]
    for bad, msg in checks:
        if bad:
            raise ValueError(msg)
    check_probs(prob, "Existing probabilities")

    actual, predicted = pred["actual_churn"], pred["predicted_churn"]
    cm = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
    for key, value in zip(("tn", "fp", "fn", "tp"), cm):
        if summary.get(key) != int(value):
            raise ValueError(f"Existing summary confusion matrix mismatch: {key}")
    for key, value in scores(actual, predicted, prob).items():
        if not np.isclose(float(summary.get(key, np.nan)), value, atol=1e-10):
            raise ValueError(f"Existing summary metric mismatch: {key}")

    banner("EXISTING RF EVALUATION REPORTS VALIDATED")
    logger.info("No evaluation was rerun.")
    logger.info("No files were overwritten.")
    logger.info("Threshold: %.2f", EXPECTED_THRESHOLD)
    logger.info("Test rows: %s", EXPECTED_TEST_ROWS)
    logger.info("=" * 65)
    return True


def main():
    banner("RF INDEPENDENT TEST EVALUATION")

    if validate_existing_reports():
        logger.info("Evaluation script completed successfully.")
        return

    for path in (MODEL_PATH, METADATA_PATH, TEST_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    logger.info("Loading RF model...")
    model = joblib.load(MODEL_PATH)
    logger.info("Loading model metadata...")
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    if metadata.get("model_name") != EXPECTED_MODEL_NAME:
        raise ValueError("Metadata model name does not match RF.")
    threshold = get_saved_threshold(metadata)

    logger.info("Loading independent test data...")
    test = pd.read_csv(TEST_PATH)
    y = load_target(test)
    X_test = validate_features(model, metadata, test)

    logger.info("Test rows: %s", len(X_test))
    logger.info("Test features: %s", X_test.shape[1])
    logger.info("Test churn distribution:\n%s", y.value_counts().sort_index())
    logger.info("Using saved OOF threshold: %.4f", threshold)

    metrics, predictions_df, predictions = evaluate_model(model, X_test, y, threshold)
    if "customerID" in test.columns:
        predictions_df.insert(0, "customerID", test["customerID"].to_numpy())

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_pred = REPORT_DIR / "test_predictions.tmp.csv"
    tmp_summary = REPORT_DIR / "test_evaluation_summary.tmp.json"
    try:
        predictions_df.to_csv(tmp_pred, index=False)
        tmp_summary.write_text(json.dumps(metrics, indent=4), encoding="utf-8")
        if PREDICTIONS_PATH.exists() or SUMMARY_PATH.exists():
            raise FileExistsError("Evaluation destination already exists. No files were overwritten.")
        tmp_pred.rename(PREDICTIONS_PATH)
        tmp_summary.rename(SUMMARY_PATH)
    finally:
        for tmp in (tmp_pred, tmp_summary):
            tmp.unlink(missing_ok=True)

    banner("RF TEST RESULTS")
    for name, value in metrics.items():
        logger.info("%s: %s", name, value)
    logger.info("\nConfusion Matrix:\n%s", confusion_matrix(y, predictions, labels=[0, 1]))
    logger.info("\nClassification Report:\n%s",
                classification_report(y, predictions, target_names=["No Churn", "Churn"], zero_division=0))
    logger.info("Predictions saved: %s", PREDICTIONS_PATH)
    logger.info("Summary saved: %s", SUMMARY_PATH)
    logger.info("Evaluation completed. Test threshold was not tuned.")


if __name__ == "__main__":
    main()