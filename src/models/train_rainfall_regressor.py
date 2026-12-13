
import os
import json
import numpy as np
import pandas as pd
import xgboost as xgb

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ============================================================
# CONFIGURATION
# ============================================================

DATA_DIR = "dataset/processed/rainfall"
MODEL_DIR = "models/rainfall"

os.makedirs(MODEL_DIR, exist_ok=True)

RAIN_THRESHOLD = 0.1

FEATURES = [
    "temperature_2m",
    "apparent_temperature",
    "relative_humidity_2m",
    "wind_speed_10m",
    "wind_direction_10m",
    "wind_gusts_10m",
    "precipitation",
    "cloud_cover",
    "shortwave_radiation",
    "hour",
    "month",
    "day_of_year",
    "day_of_week",
    "is_daytime",
    "is_raining",
    "is_heavy_rain",
    "temperature_wind_interaction",
    "temperature_humidity_interaction",
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos"
]

TARGET = "target_precipitation"

# ============================================================
# LOAD DATA
# ============================================================

print("Loading rainfall datasets...")

train = pd.read_csv(f"{DATA_DIR}/train.csv")
validation = pd.read_csv(f"{DATA_DIR}/validation.csv")

# ============================================================
# SELECT RAINY OBSERVATIONS
# ============================================================

# Train only on observations where next-hour rainfall
# is at least 0.1 mm.

train_rain = train[
    train[TARGET] >= RAIN_THRESHOLD
].copy()

validation_rain = validation[
    validation[TARGET] >= RAIN_THRESHOLD
].copy()

print("\n========== RAINFALL AMOUNT DATA ==========")

print("Training rainy samples:", len(train_rain))
print("Validation rainy samples:", len(validation_rain))

print(
    "Training rainfall range:",
    train_rain[TARGET].min(),
    "to",
    train_rain[TARGET].max()
)

print(
    "Validation rainfall range:",
    validation_rain[TARGET].min(),
    "to",
    validation_rain[TARGET].max()
)

# ============================================================
# PREPARE FEATURES AND TARGET
# ============================================================

X_train = train_rain[FEATURES]
X_val = validation_rain[FEATURES]

# Log transformation for skewed rainfall distribution.
y_train = np.log1p(
    train_rain[TARGET].to_numpy()
)

y_val = np.log1p(
    validation_rain[TARGET].to_numpy()
)

dtrain = xgb.DMatrix(
    X_train,
    label=y_train,
    feature_names=FEATURES
)

dval = xgb.DMatrix(
    X_val,
    label=y_val,
    feature_names=FEATURES
)

# ============================================================
# XGBOOST REGRESSOR PARAMETERS
# ============================================================

params = {
    "objective": "reg:squarederror",
    "eval_metric": "mae",

    "max_depth": 7,
    "learning_rate": 0.05,

    "subsample": 0.8,
    "colsample_bytree": 0.8,

    "min_child_weight": 5,

    "reg_alpha": 0.1,
    "reg_lambda": 1.0,

    "tree_method": "hist",
    "seed": 42
}

# ============================================================
# TRAIN
# ============================================================

print("\n========== TRAINING RAINFALL REGRESSOR ==========")

model = xgb.train(
    params=params,
    dtrain=dtrain,
    num_boost_round=1000,

    evals=[
        (dtrain, "train"),
        (dval, "validation")
    ],

    early_stopping_rounds=50,
    verbose_eval=50
)

print("\nBest iteration:", model.best_iteration)
print("Best validation MAE (log scale):", model.best_score)

# ============================================================
# VALIDATION PREDICTIONS
# ============================================================

print("\nGenerating validation predictions...")

predictions_log = model.predict(
    dval,
    iteration_range=(0, model.best_iteration + 1)
)

# Convert predictions back to millimetres.
predictions = np.expm1(predictions_log)

# Rainfall cannot be negative.
predictions = np.maximum(predictions, 0)

actual = validation_rain[TARGET].to_numpy()

# ============================================================
# PERSISTENCE BASELINE
# ============================================================

# Current-hour precipitation is the persistence prediction
# for next-hour precipitation.

persistence = validation_rain[
    "precipitation"
].to_numpy()

# ============================================================
# EVALUATION
# ============================================================

def evaluate(name, actual, predicted):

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


print("\n========== VALIDATION AMOUNT PERFORMANCE ==========")

xgb_results = evaluate(
    "XGBoost Regressor",
    actual,
    predictions
)

baseline_results = evaluate(
    "Persistence Baseline",
    actual,
    persistence
)

improvement = (
    (baseline_results["mae"] - xgb_results["mae"])
    / baseline_results["mae"]
) * 100

print(
    "\nMAE improvement over persistence:",
    round(improvement, 2),
    "%"
)

# ============================================================
# SAVE MODEL AND RESULTS
# ============================================================

model_path = f"{MODEL_DIR}/rainfall_regressor.json"

model.save_model(model_path)

results = {
    "best_iteration": int(model.best_iteration),
    "rain_threshold_mm": RAIN_THRESHOLD,
    "xgboost": xgb_results,
    "persistence": baseline_results,
    "mae_improvement_percent": float(improvement)
}

with open(
    f"{MODEL_DIR}/regressor_validation_results.json",
    "w"
) as file:
    json.dump(results, file, indent=4)

print("\nSaved model:", model_path)
print("Saved validation results.")

print("\nRainfall regressor training completed.")
