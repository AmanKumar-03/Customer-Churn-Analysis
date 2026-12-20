"""Random Forest : training pipeline for IBM Telco Customer Churn. Preserves existing artifacts."""

import json
import logging

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.config import (
    PROCESSED_DATA_DIR, MODEL_DIR, EVALUATION_REPORT_DIR,
    TARGET_COLUMN, ID_COLUMN, RANDOM_STATE, CV_FOLDS,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

TRAIN_PATH = PROCESSED_DATA_DIR / "train_engineered.csv"
MODEL_PATH = MODEL_DIR / "random_forest_pipeline.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.json"
OOF_REPORT_PATH = EVALUATION_REPORT_DIR / "random_forest_predictions.csv"
THRESHOLD_REPORT_PATH = EVALUATION_REPORT_DIR / "random_forest_threshold_comparison.csv"
OUTPUT_PATHS = [MODEL_PATH, METADATA_PATH, OOF_REPORT_PATH, THRESHOLD_REPORT_PATH]

MODEL_NAME = "Random Forest"
EXPECTED_FEATURE_COUNT = 28
EXPECTED_THRESHOLD = 0.47
MIN_PRECISION = 0.60
THRESHOLDS = np.round(np.arange(0.10, 0.81, 0.01), 2)

RF_PARAMS = {
    "n_estimators": 800,
    "max_depth": 15,
    "min_samples_split": 5,
    "min_samples_leaf": 10,
    "max_features": 0.4,
    "class_weight": {0: 1, 1: 1.5},
    "max_samples": 0.65,
    "bootstrap": True,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}


def banner(title):
    logger.info("=" * 60)
    logger.info(title)
    logger.info("=" * 60)


def validate_existing_artifacts():
    existing = [p for p in OUTPUT_PATHS if p.exists()]
    if not existing:
        return False
    if len(existing) != len(OUTPUT_PATHS):
        missing = [str(p) for p in OUTPUT_PATHS if not p.exists()]
        raise FileExistsError("Incomplete RF artifacts detected.\n"
                              "No files were modified.\nMissing files:\n" + "\n".join(missing))

    banner("EXISTING RF ARTIFACTS DETECTED")
    model = joblib.load(MODEL_PATH)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))

    if metadata.get("model_name") != MODEL_NAME:
        raise ValueError("Unexpected model name.")
    features = metadata.get("features", [])
    if len(features) != EXPECTED_FEATURE_COUNT:
        raise ValueError(f"Expected {EXPECTED_FEATURE_COUNT} features, found {len(features)}.")
    if list(model.feature_names_in_) != features:
        raise ValueError("Model feature names do not match metadata.")
    if not np.isclose(metadata.get("threshold", -1), EXPECTED_THRESHOLD):
        raise ValueError("Unexpected saved threshold.")

    oof = pd.read_csv(OOF_REPORT_PATH)
    report = pd.read_csv(THRESHOLD_REPORT_PATH)
    if oof.empty or report.empty:
        raise ValueError("An existing report is empty.")
    if "threshold" not in report.columns:
        raise ValueError("Threshold column missing.")

    selected = report[np.isclose(report["threshold"], EXPECTED_THRESHOLD)]
    if selected.empty:
        raise ValueError(f"Threshold {EXPECTED_THRESHOLD} not found.")
    selected = selected.iloc[0]
    if not bool(selected["precision_constraint_met"]):
        raise ValueError(f"Threshold {EXPECTED_THRESHOLD} does not meet precision constraint.")

    logger.info("Existing model verified successfully.")
    logger.info("Model: %s", metadata["model_name"])
    logger.info("Feature count: %s", len(features))
    logger.info("Threshold: %.2f", metadata["threshold"])
    logger.info("OOF precision: %.4f", selected["precision"])
    logger.info("OOF recall: %.4f", selected["recall"])
    logger.info("OOF F1: %.4f", selected["f1"])
    logger.info("Existing reports verified.")
    logger.info("No files were overwritten.")
    return True


def load_data():
    if not TRAIN_PATH.exists():
        raise FileNotFoundError(f"Training data not found: {TRAIN_PATH}")

    data = pd.read_csv(TRAIN_PATH)
    if data.columns.duplicated().any():
        raise ValueError("Duplicate column names detected.")
    for col in (TARGET_COLUMN, ID_COLUMN):
        if col not in data.columns:
            raise ValueError(f"Required column '{col}' not found.")

    y = data[TARGET_COLUMN].copy()
    if set(y.dropna().unique()) <= {"No", "Yes"}:
        y = y.map({"No": 0, "Yes": 1})
    y = pd.to_numeric(y, errors="coerce")
    if y.isna().any():
        raise ValueError("Invalid or missing target labels.")
    y = y.astype(int)
    if set(y.unique()) != {0, 1}:
        raise ValueError("Target must contain both binary classes.")

    X = data.drop(columns=[TARGET_COLUMN, ID_COLUMN])
    if X.empty:
        raise ValueError("No model features found.")
    if X.isna().all().any():
        raise ValueError("One or more features contain only missing values.")
    if X.shape[1] != EXPECTED_FEATURE_COUNT:
        raise ValueError(f"Expected {EXPECTED_FEATURE_COUNT} features, found {X.shape[1]}.")

    logger.info("Training rows: %s", len(X))
    logger.info("Feature count: %s", X.shape[1])
    logger.info("Target distribution:\n%s", y.value_counts().sort_index())
    return X, y


def create_pipeline(X):
    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = X.select_dtypes(exclude=["number"]).columns.tolist()

    transformers = []
    if numeric:
        transformers.append(("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median"))]), numeric))
    if categorical:
        transformers.append(("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))]), categorical))

    pipeline = Pipeline([
        ("preprocessor", ColumnTransformer(transformers=transformers, remainder="drop")),
        ("classifier", RandomForestClassifier(**RF_PARAMS)),
    ])
    logger.info("Numeric features: %s", len(numeric))
    logger.info("Categorical features: %s", len(categorical))
    return pipeline, numeric, categorical


def select_threshold(y, prob):
    if not np.isfinite(prob).all():
        raise ValueError("Invalid OOF probabilities.")
    if ((prob < 0) | (prob > 1)).any():
        raise ValueError("Probabilities outside [0, 1].")

    rows = []
    for t in THRESHOLDS:
        pred = (prob >= t).astype(int)
        precision = precision_score(y, pred, zero_division=0)
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        rows.append({
            "threshold": float(t),
            "accuracy": float(accuracy_score(y, pred)),
            "precision": float(precision),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "f1": float(f1_score(y, pred, zero_division=0)),
            "precision_constraint_met": bool(precision >= MIN_PRECISION),
            "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
        })

    results = pd.DataFrame(rows)
    eligible = results[results["precision_constraint_met"]]
    if eligible.empty:
        raise RuntimeError(f"No threshold achieved precision >= {MIN_PRECISION:.2f}.")

    best = eligible.sort_values(by=["recall", "f1", "threshold"],
                                ascending=[False, False, False]).iloc[0]
    return float(best["threshold"]), results, best


def train():
    if validate_existing_artifacts():
        logger.info("RF is already trained and validated.")
        return

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    EVALUATION_REPORT_DIR.mkdir(parents=True, exist_ok=True)

    X, y = load_data()
    pipeline, numeric, categorical = create_pipeline(X)
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    logger.info("Generating %s-fold OOF predictions...", CV_FOLDS)
    prob = cross_val_predict(clone(pipeline), X, y, cv=cv,
                             method="predict_proba", n_jobs=1)[:, 1]

    threshold, threshold_results, best = select_threshold(y.to_numpy(), prob)
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    roc_auc = roc_auc_score(y, prob)
    avg_precision = average_precision_score(y, prob)

    banner("RF RESULTS")
    logger.info("Threshold: %.2f", threshold)
    logger.info("Accuracy: %.4f", best["accuracy"])
    logger.info("Precision: %.4f", best["precision"])
    logger.info("Recall: %.4f", best["recall"])
    logger.info("F1-score: %.4f", best["f1"])
    logger.info("ROC-AUC: %.4f", roc_auc)
    logger.info("Average Precision: %.4f", avg_precision)
    logger.info("Confusion matrix: TN=%s FP=%s FN=%s TP=%s", tn, fp, fn, tp)

    logger.info("Fitting final RF model...")
    pipeline.fit(X, y)

    metadata = {
        "model_name": MODEL_NAME,
        "model_version": "RF",
        "model_parameters": {**RF_PARAMS, "class_weight": {"0": 1, "1": 1.5}},
        "training_rows": int(len(X)),
        "feature_count": int(X.shape[1]),
        "features": X.columns.tolist(),
        "numeric_features": numeric,
        "categorical_features": categorical,
        "random_state": RANDOM_STATE,
        "cv_folds": CV_FOLDS,
        "threshold": threshold,
        "minimum_precision": MIN_PRECISION,
        "threshold_policy": {
            "primary_objective": "maximize_recall",
            "first_tie_breaker": "maximize_f1",
            "second_tie_breaker": "highest_threshold",
            "selection_source": "training OOF predictions",
        },
        "oof_accuracy": float(best["accuracy"]),
        "oof_precision": float(best["precision"]),
        "oof_recall": float(best["recall"]),
        "oof_f1": float(best["f1"]),
        "oof_roc_auc": float(roc_auc),
        "oof_average_precision": float(avg_precision),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "test_data_used_during_training": False,
    }
    oof_report = pd.DataFrame({
        "actual_churn": y.to_numpy(),
        "churn_probability": prob,
        "predicted_churn": pred,
        "threshold": threshold,
    })

    existing = [str(p) for p in OUTPUT_PATHS if p.exists()]  # final overwrite protection
    if existing:
        raise FileExistsError("Refusing to overwrite existing RF outputs:\n"
                              + "\n".join(existing))

    joblib.dump(pipeline, MODEL_PATH)
    oof_report.to_csv(OOF_REPORT_PATH, index=False)
    threshold_results.to_csv(THRESHOLD_REPORT_PATH, index=False)
    METADATA_PATH.write_text(json.dumps(metadata, indent=4), encoding="utf-8")

    banner("RF TRAINING COMPLETED")
    logger.info("Model saved: %s", MODEL_PATH)
    logger.info("Metadata saved: %s", METADATA_PATH)
    logger.info("OOF predictions saved: %s", OOF_REPORT_PATH)
    logger.info("Threshold report saved: %s", THRESHOLD_REPORT_PATH)
    logger.info("Selected threshold: %.2f", threshold)
    logger.info("Independent test data was not accessed.")


if __name__ == "__main__":
    train()