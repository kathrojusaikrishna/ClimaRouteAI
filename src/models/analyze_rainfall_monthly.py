
import json
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score
)

DATA_DIR = "dataset/processed/rainfall"
MODEL_DIR = "models/rainfall"

# Load model
model = xgb.Booster()
model.load_model(
    f"{MODEL_DIR}/rainfall_classifier.json"
)

features = joblib.load(
    f"{MODEL_DIR}/rainfall_features.pkl"
)

with open(f"{MODEL_DIR}/classifier_config.json") as f:
    config = json.load(f)

threshold = config["threshold"]
best_iteration = config["best_iteration"]

# Load test data
test = pd.read_csv(f"{DATA_DIR}/test.csv")

test["target_time"] = pd.to_datetime(
    test["target_time"],
    utc=True
)

# Generate predictions
dtest = xgb.DMatrix(
    test[features],
    feature_names=features
)

probabilities = model.predict(
    dtest,
    iteration_range=(0, best_iteration + 1)
)

test["xgb_probability"] = probabilities

test["xgb_prediction"] = (
    probabilities >= threshold
).astype(int)

# Persistence prediction
test["persistence_prediction"] = (
    test["precipitation"] >= 0.1
).astype(int)

test["actual"] = test["rain_event"].astype(int)

# Monthly evaluation
print("\n========== MONTHLY RAINFALL PERFORMANCE ==========")

results = []

for month, group in test.groupby(
    test["target_time"].dt.month
):

    actual = group["actual"]

    xgb_pred = group["xgb_prediction"]
    persistence_pred = group["persistence_prediction"]

    result = {
        "month": int(month),
        "rain_percentage": actual.mean() * 100,

        "xgb_precision": precision_score(
            actual, xgb_pred, zero_division=0
        ),
        "xgb_recall": recall_score(
            actual, xgb_pred, zero_division=0
        ),
        "xgb_f1": f1_score(
            actual, xgb_pred, zero_division=0
        ),
        "xgb_pr_auc": average_precision_score(
            actual, group["xgb_probability"]
        ),

        "persistence_precision": precision_score(
            actual, persistence_pred, zero_division=0
        ),
        "persistence_recall": recall_score(
            actual, persistence_pred, zero_division=0
        ),
        "persistence_f1": f1_score(
            actual, persistence_pred, zero_division=0
        )
    }

    results.append(result)

    print(f"\nMonth: {month}")
    print(
        f"Rain percentage: {result['rain_percentage']:.2f}%"
    )

    print(
        f"XGBoost | "
        f"Precision: {result['xgb_precision']:.4f} | "
        f"Recall: {result['xgb_recall']:.4f} | "
        f"F1: {result['xgb_f1']:.4f} | "
        f"PR-AUC: {result['xgb_pr_auc']:.4f}"
    )

    print(
        f"Persistence | "
        f"Precision: {result['persistence_precision']:.4f} | "
        f"Recall: {result['persistence_recall']:.4f} | "
        f"F1: {result['persistence_f1']:.4f}"
    )

# Save results
results_df = pd.DataFrame(results)

results_df.to_csv(
    f"{MODEL_DIR}/monthly_test_performance.csv",
    index=False
)

print("\nMonthly analysis saved.")
