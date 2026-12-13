
import os
import json
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# ============================================================
# CONFIGURATION
# ============================================================

DATA_DIR = "dataset/processed/rainfall"
MODEL_DIR = "models/rainfall"

os.makedirs(MODEL_DIR, exist_ok=True)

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

TARGET = "rain_event"

# ============================================================
# LOAD DATA
# ============================================================

print("Loading rainfall datasets...")

train = pd.read_csv(f"{DATA_DIR}/train.csv")
validation = pd.read_csv(f"{DATA_DIR}/validation.csv")

X_train = train[FEATURES]
y_train = train[TARGET].astype(int)

X_val = validation[FEATURES]
y_val = validation[TARGET].astype(int)

print("\nTraining shape:", X_train.shape)
print("Validation shape:", X_val.shape)

# ============================================================
# CLASS DISTRIBUTION
# ============================================================

positive = int(y_train.sum())
negative = len(y_train) - positive

scale_pos_weight = negative / positive

print("\n========== CLASS DISTRIBUTION ==========")

print("Positive samples:", positive)
print("Negative samples:", negative)

print("Scale pos weight:", round(scale_pos_weight, 4))

# ============================================================
# CREATE DMATRIX
# ============================================================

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
# XGBOOST PARAMETERS
# ============================================================

params = {
    "objective": "binary:logistic",
    "eval_metric": "aucpr",

    "max_depth": 8,
    "learning_rate": 0.05,

    "subsample": 0.8,
    "colsample_bytree": 0.8,

    "min_child_weight": 5,
    "gamma": 0.1,

    "reg_alpha": 0.1,
    "reg_lambda": 1.0,

    "scale_pos_weight": scale_pos_weight,

    "tree_method": "hist",
    "seed": 42
}

# ============================================================
# TRAIN MODEL
# ============================================================

print("\n========== TRAINING XGBOOST CLASSIFIER ==========")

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
print("Best validation score:", model.best_score)

# ============================================================
# VALIDATION PREDICTIONS
# ============================================================

print("\nGenerating validation predictions...")

val_probabilities = model.predict(dval)

# ============================================================
# VALIDATION METRICS
# ============================================================

pr_auc = average_precision_score(
    y_val,
    val_probabilities
)

roc_auc = roc_auc_score(
    y_val,
    val_probabilities
)

print("\n========== VALIDATION PERFORMANCE ==========")

print("PR-AUC:", round(pr_auc, 5))
print("ROC-AUC:", round(roc_auc, 5))

# ============================================================
# THRESHOLD ANALYSIS
# ============================================================

print("\n========== THRESHOLD ANALYSIS ==========")

threshold_results = []

for threshold in np.arange(0.1, 0.91, 0.05):

    predictions = (
        val_probabilities >= threshold
    ).astype(int)

    precision = precision_score(
        y_val,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_val,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_val,
        predictions,
        zero_division=0
    )

    threshold_results.append({
        "threshold": round(float(threshold), 2),
        "precision": precision,
        "recall": recall,
        "f1": f1
    })

    print(
        f"Threshold: {threshold:.2f} | "
        f"Precision: {precision:.4f} | "
        f"Recall: {recall:.4f} | "
        f"F1: {f1:.4f}"
    )

# ============================================================
# SELECT BEST F1 THRESHOLD
# ============================================================

best_result = max(
    threshold_results,
    key=lambda item: item["f1"]
)

best_threshold = best_result["threshold"]

print("\n========== BEST VALIDATION THRESHOLD ==========")

print("Threshold:", best_threshold)
print("Precision:", round(best_result["precision"], 4))
print("Recall:", round(best_result["recall"], 4))
print("F1:", round(best_result["f1"], 4))

best_predictions = (
    val_probabilities >= best_threshold
).astype(int)

print("\nConfusion matrix:")
print(confusion_matrix(y_val, best_predictions))

print("\nClassification report:")
print(
    classification_report(
        y_val,
        best_predictions,
        zero_division=0
    )
)

# ============================================================
# SAVE MODEL AND CONFIGURATION
# ============================================================

model_path = f"{MODEL_DIR}/rainfall_classifier.json"

model.save_model(model_path)

joblib.dump(
    FEATURES,
    f"{MODEL_DIR}/rainfall_features.pkl"
)

configuration = {
    "threshold": best_threshold,
    "rain_threshold_mm": 0.1,
    "best_iteration": model.best_iteration,
    "validation_pr_auc": float(pr_auc),
    "validation_roc_auc": float(roc_auc),
    "validation_precision": float(best_result["precision"]),
    "validation_recall": float(best_result["recall"]),
    "validation_f1": float(best_result["f1"])
}

with open(
    f"{MODEL_DIR}/classifier_config.json",
    "w"
) as file:
    json.dump(configuration, file, indent=4)

print("\nSaved model:", model_path)
print("Saved threshold configuration.")
print("\nRainfall classifier training completed.")
