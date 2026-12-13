
import os
import json
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    confusion_matrix
)

# ============================================================
# CONFIGURATION
# ============================================================

DATA_DIR = "dataset/processed/rainfall"
MODEL_DIR = "models/rainfall"

RAIN_THRESHOLD = 0.1

# ============================================================
# LOAD MODELS AND CONFIGURATIONS
# ============================================================

print("Loading rainfall models...")

classifier = xgb.Booster()
classifier.load_model(
    f"{MODEL_DIR}/rainfall_classifier.json"
)

regressor = xgb.Booster()
regressor.load_model(
    f"{MODEL_DIR}/rainfall_regressor.json"
)

features = joblib.load(
    f"{MODEL_DIR}/rainfall_features.pkl"
)

with open(
    f"{MODEL_DIR}/classifier_config.json"
) as file:
    classifier_config = json.load(file)

with open(
    f"{MODEL_DIR}/regressor_validation_results.json"
) as file:
    regressor_config = json.load(file)

classifier_iteration = classifier_config["best_iteration"]
regressor_iteration = regressor_config["best_iteration"]

# Use the threshold selected on validation data.
classifier_threshold = classifier_config["threshold"]

print("Classifier threshold:", classifier_threshold)
print("Classifier iteration:", classifier_iteration)
print("Regressor iteration:", regressor_iteration)

# ============================================================
# LOAD TEST DATA
# ============================================================

print("\nLoading untouched test data...")

test = pd.read_csv(
    f"{DATA_DIR}/test.csv"
)

X_test = test[features]

actual_rainfall = test[
    "target_precipitation"
].to_numpy()

actual_event = test[
    "rain_event"
].to_numpy().astype(int)

print("Test shape:", X_test.shape)

# ============================================================
# CREATE DMATRIX
# ============================================================

dtest = xgb.DMatrix(
    X_test,
    feature_names=features
)

# ============================================================
# STAGE 1: RAINFALL CLASSIFICATION
# ============================================================

print("\n========== STAGE 1: RAINFALL CLASSIFICATION ==========")

rain_probabilities = classifier.predict(
    dtest,
    iteration_range=(0, classifier_iteration + 1)
)

rain_predictions = (
    rain_probabilities >= classifier_threshold
).astype(int)

print(
    "PR-AUC:",
    round(
        average_precision_score(
            actual_event,
            rain_probabilities
        ),
        5
    )
)

print(
    "ROC-AUC:",
    round(
        roc_auc_score(
            actual_event,
            rain_probabilities
        ),
        5
    )
)

print(
    "Precision:",
    round(
        precision_score(
            actual_event,
            rain_predictions,
            zero_division=0
        ),
        5
    )
)

print(
    "Recall:",
    round(
        recall_score(
            actual_event,
            rain_predictions,
            zero_division=0
        ),
        5
    )
)

print(
    "F1:",
    round(
        f1_score(
            actual_event,
            rain_predictions,
            zero_division=0
        ),
        5
    )
)

print("\nClassification confusion matrix:")
print(
    confusion_matrix(
        actual_event,
        rain_predictions
    )
)

# ============================================================
# STAGE 2: RAINFALL AMOUNT REGRESSION
# ============================================================

print("\n========== STAGE 2: RAINFALL AMOUNT ==========")

rainfall_log_predictions = regressor.predict(
    dtest,
    iteration_range=(0, regressor_iteration + 1)
)

# Convert log1p predictions back to millimetres.
rainfall_amount_predictions = np.expm1(
    rainfall_log_predictions
)

# Enforce non-negative rainfall.
rainfall_amount_predictions = np.maximum(
    rainfall_amount_predictions,
    0
)

# ============================================================
# COMPLETE TWO-STAGE PIPELINE
# ============================================================

print("\n========== COMPLETE RAINFALL PIPELINE ==========")

# If classifier predicts no rain, output zero.
# Otherwise, use the regressor's rainfall estimate.

pipeline_predictions = np.where(
    rain_predictions == 1,
    rainfall_amount_predictions,
    0
)

# ============================================================
# PERSISTENCE BASELINE
# ============================================================

# Previous-hour rainfall is used as next-hour prediction.
persistence_predictions = test[
    "precipitation"
].to_numpy()

# ============================================================
# EVALUATION FUNCTION
# ============================================================

def evaluate_amount(name, actual, predicted):

    mae = mean_absolute_error(
        actual,
        predicted
    )

    rmse = np.sqrt(
        mean_squared_error(
            actual,
            predicted
        )
    )

    r2 = r2_score(
        actual,
        predicted
    )

    print(f"\n{name}")
    print("MAE:", round(mae, 5), "mm")
    print("RMSE:", round(rmse, 5), "mm")
    print("R2:", round(r2, 5))

    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "r2": float(r2)
    }

# ============================================================
# ALL-OBSERVATION EVALUATION
# ============================================================

print("\n========== ALL TEST OBSERVATIONS ==========")

pipeline_results = evaluate_amount(
    "Two-stage XGBoost pipeline",
    actual_rainfall,
    pipeline_predictions
)

persistence_results = evaluate_amount(
    "Persistence baseline",
    actual_rainfall,
    persistence_predictions
)

improvement = (
    (
        persistence_results["mae"]
        - pipeline_results["mae"]
    )
    / persistence_results["mae"]
) * 100

print(
    "\nMAE improvement over persistence:",
    round(improvement, 2),
    "%"
)

# ============================================================
# ACTUAL RAINY OBSERVATIONS
# ============================================================

print("\n========== ACTUAL RAINY OBSERVATIONS ==========")

rainy_mask = actual_rainfall >= RAIN_THRESHOLD

actual_rainy = actual_rainfall[rainy_mask]

pipeline_rainy = pipeline_predictions[rainy_mask]

persistence_rainy = persistence_predictions[rainy_mask]

regressor_rainy = rainfall_amount_predictions[rainy_mask]

print("Actual rainy observations:", len(actual_rainy))

# This is the complete pipeline on actual rainy observations.
pipeline_rainy_results = evaluate_amount(
    "Pipeline on actual rainy observations",
    actual_rainy,
    pipeline_rainy
)

# This is an oracle-gated diagnostic:
# It evaluates the regressor only where rain actually occurred.
# It is NOT a deployable pipeline metric.

oracle_results = evaluate_amount(
    "Regressor alone on actual rainy observations",
    actual_rainy,
    regressor_rainy
)

persistence_rainy_results = evaluate_amount(
    "Persistence on actual rainy observations",
    actual_rainy,
    persistence_rainy
)

# ============================================================
# FALSE POSITIVE AND FALSE NEGATIVE ANALYSIS
# ============================================================

print("\n========== RAIN EVENT ERRORS ==========")

false_positives = np.sum(
    (actual_event == 0) & (rain_predictions == 1)
)

false_negatives = np.sum(
    (actual_event == 1) & (rain_predictions == 0)
)

true_positives = np.sum(
    (actual_event == 1) & (rain_predictions == 1)
)

true_negatives = np.sum(
    (actual_event == 0) & (rain_predictions == 0)
)

print("True positives:", true_positives)
print("True negatives:", true_negatives)
print("False positives:", false_positives)
print("False negatives:", false_negatives)

# ============================================================
# SAVE PREDICTIONS
# ============================================================

output = test[
    ["time", "target_time", "point_id"]
].copy()

output["actual_rainfall"] = actual_rainfall
output["rain_probability"] = rain_probabilities
output["rain_event_prediction"] = rain_predictions

output["regressor_amount_mm"] = (
    rainfall_amount_predictions
)

output["pipeline_amount_mm"] = (
    pipeline_predictions
)

output["persistence_amount_mm"] = (
    persistence_predictions
)

output.to_csv(
    f"{MODEL_DIR}/test_pipeline_predictions.csv",
    index=False
)

# ============================================================
# SAVE RESULTS
# ============================================================

results = {
    "classifier_threshold": float(classifier_threshold),

    "classifier": {
        "precision": float(
            precision_score(
                actual_event,
                rain_predictions,
                zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                actual_event,
                rain_predictions,
                zero_division=0
            )
        ),
        "f1": float(
            f1_score(
                actual_event,
                rain_predictions,
                zero_division=0
            )
        )
    },

    "pipeline_all_observations": pipeline_results,
    "persistence_all_observations": persistence_results,

    "pipeline_actual_rainy_observations": pipeline_rainy_results,
    "regressor_oracle_actual_rainy_observations": oracle_results,
    "persistence_actual_rainy_observations": persistence_rainy_results,

    "mae_improvement_percent": float(improvement),

    "true_positives": int(true_positives),
    "true_negatives": int(true_negatives),
    "false_positives": int(false_positives),
    "false_negatives": int(false_negatives)
}

with open(
    f"{MODEL_DIR}/test_pipeline_results.json",
    "w"
) as file:
    json.dump(results, file, indent=4)

print("\nSaved predictions and evaluation results.")
print("\nComplete rainfall pipeline evaluation finished.")
