
import json
import numpy as np
import pandas as pd
import xgboost as xgb
import joblib

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    average_precision_score
)

MODEL_DIR = "models/rainfall"
DATA_DIR = "dataset/processed/rainfall"

# Load models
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

with open(f"{MODEL_DIR}/classifier_config.json") as f:
    classifier_config = json.load(f)

with open(f"{MODEL_DIR}/regressor_validation_results.json") as f:
    regressor_config = json.load(f)

with open(f"{MODEL_DIR}/pipeline_threshold.json") as f:
    threshold_config = json.load(f)

threshold = threshold_config["threshold"]

# Load untouched test data
test = pd.read_csv(f"{DATA_DIR}/test.csv")

X_test = test[features]
actual = test["target_precipitation"].to_numpy()

dtest = xgb.DMatrix(
    X_test,
    feature_names=features
)

# Classifier predictions
probabilities = classifier.predict(
    dtest,
    iteration_range=(
        0,
        classifier_config["best_iteration"] + 1
    )
)

# Regressor predictions
amount_log = regressor.predict(
    dtest,
    iteration_range=(
        0,
        regressor_config["best_iteration"] + 1
    )
)

amount_predictions = np.maximum(
    np.expm1(amount_log),
    0
)

# Optimized complete pipeline
predicted_events = probabilities >= threshold

pipeline_predictions = np.where(
    predicted_events,
    amount_predictions,
    0
)

# Persistence baseline
persistence = test["precipitation"].to_numpy()

# Classification metrics
actual_events = test["rain_event"].to_numpy()

print("\n========== OPTIMIZED TEST PIPELINE ==========")
print("Threshold:", threshold)

print(
    "PR-AUC:",
    average_precision_score(actual_events, probabilities)
)

print(
    "Precision:",
    precision_score(actual_events, predicted_events)
)

print(
    "Recall:",
    recall_score(actual_events, predicted_events)
)

print(
    "F1:",
    f1_score(actual_events, predicted_events)
)

print("\nConfusion matrix:")
print(
    confusion_matrix(actual_events, predicted_events)
)

# Complete pipeline metrics
pipeline_mae = mean_absolute_error(
    actual,
    pipeline_predictions
)

pipeline_rmse = np.sqrt(
    mean_squared_error(actual, pipeline_predictions)
)

pipeline_r2 = r2_score(
    actual,
    pipeline_predictions
)

baseline_mae = mean_absolute_error(
    actual,
    persistence
)

baseline_rmse = np.sqrt(
    mean_squared_error(actual, persistence)
)

baseline_r2 = r2_score(
    actual,
    persistence
)

improvement = (
    (baseline_mae - pipeline_mae)
    / baseline_mae
) * 100

print("\n========== ALL TEST OBSERVATIONS ==========")

print("\nOptimized pipeline")
print("MAE:", pipeline_mae)
print("RMSE:", pipeline_rmse)
print("R2:", pipeline_r2)

print("\nPersistence baseline")
print("MAE:", baseline_mae)
print("RMSE:", baseline_rmse)
print("R2:", baseline_r2)

print("\nMAE improvement:", improvement, "%")

# Save results
results = {
    "threshold": float(threshold),
    "test_pr_auc": float(
        average_precision_score(actual_events, probabilities)
    ),
    "test_precision": float(
        precision_score(actual_events, predicted_events)
    ),
    "test_recall": float(
        recall_score(actual_events, predicted_events)
    ),
    "test_f1": float(
        f1_score(actual_events, predicted_events)
    ),
    "pipeline_mae": float(pipeline_mae),
    "pipeline_rmse": float(pipeline_rmse),
    "pipeline_r2": float(pipeline_r2),
    "persistence_mae": float(baseline_mae),
    "persistence_rmse": float(baseline_rmse),
    "persistence_r2": float(baseline_r2),
    "mae_improvement_percent": float(improvement)
}

with open(
    f"{MODEL_DIR}/optimized_test_results.json",
    "w"
) as f:
    json.dump(results, f, indent=4)

print("\nSaved optimized test results.")
