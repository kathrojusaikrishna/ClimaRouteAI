
import json
import numpy as np
import pandas as pd
import xgboost as xgb
import joblib

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error
)

DATA_DIR = "dataset/processed/rainfall"
MODEL_DIR = "models/rainfall"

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

classifier_iteration = classifier_config["best_iteration"]
regressor_iteration = regressor_config["best_iteration"]

# Load validation data only
validation = pd.read_csv(
    f"{DATA_DIR}/validation.csv"
)

X_val = validation[features]

actual = validation[
    "target_precipitation"
].to_numpy()

dval = xgb.DMatrix(
    X_val,
    feature_names=features
)

# Generate model probabilities
probabilities = classifier.predict(
    dval,
    iteration_range=(0, classifier_iteration + 1)
)

# Generate rainfall amount predictions
amount_log = regressor.predict(
    dval,
    iteration_range=(0, regressor_iteration + 1)
)

amount_predictions = np.maximum(
    np.expm1(amount_log),
    0
)

# Persistence baseline
persistence = validation[
    "precipitation"
].to_numpy()

# ============================================================
# THRESHOLD OPTIMIZATION
# ============================================================

results = []

print("\n========== END-TO-END THRESHOLD ANALYSIS ==========")

for threshold in np.arange(0.05, 0.96, 0.025):

    pipeline_predictions = np.where(
        probabilities >= threshold,
        amount_predictions,
        0
    )

    mae = mean_absolute_error(
        actual,
        pipeline_predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            actual,
            pipeline_predictions
        )
    )

    results.append({
        "threshold": float(threshold),
        "mae": float(mae),
        "rmse": float(rmse)
    })

    print(
        f"Threshold: {threshold:.3f} | "
        f"MAE: {mae:.6f} | "
        f"RMSE: {rmse:.6f}"
    )

# Find the threshold minimizing validation MAE
best_result = min(
    results,
    key=lambda item: item["mae"]
)

# Baseline
baseline_mae = mean_absolute_error(
    actual,
    persistence
)

baseline_rmse = np.sqrt(
    mean_squared_error(
        actual,
        persistence
    )
)

improvement = (
    (baseline_mae - best_result["mae"])
    / baseline_mae
) * 100

print("\n========== OPTIMAL PIPELINE THRESHOLD ==========")

print("Best threshold:", best_result["threshold"])
print("Best validation MAE:", best_result["mae"])
print("Best validation RMSE:", best_result["rmse"])

print("\nPersistence MAE:", baseline_mae)
print("Persistence RMSE:", baseline_rmse)

print(
    "MAE improvement:",
    round(improvement, 2),
    "%"
)

# Save threshold separately.
# Do not overwrite the classifier's original F1 threshold.

with open(
    f"{MODEL_DIR}/pipeline_threshold.json",
    "w"
) as f:
    json.dump({
        "threshold": best_result["threshold"],
        "validation_mae": best_result["mae"],
        "validation_rmse": best_result["rmse"],
        "persistence_mae": float(baseline_mae),
        "persistence_rmse": float(baseline_rmse)
    }, f, indent=4)

print("\nSaved optimized pipeline threshold.")
