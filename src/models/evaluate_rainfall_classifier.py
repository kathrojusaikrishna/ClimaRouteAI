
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
    accuracy_score,
    confusion_matrix,
    classification_report
)

# ============================================================
# CONFIGURATION
# ============================================================

DATA_DIR = "dataset/processed/rainfall"
MODEL_DIR = "models/rainfall"

RAIN_THRESHOLD = 0.1

# ============================================================
# LOAD MODEL AND CONFIGURATION
# ============================================================

print("Loading classifier...")

model = xgb.Booster()
model.load_model(
    f"{MODEL_DIR}/rainfall_classifier.json"
)

features = joblib.load(
    f"{MODEL_DIR}/rainfall_features.pkl"
)

with open(
    f"{MODEL_DIR}/classifier_config.json"
) as file:
    config = json.load(file)

best_iteration = config["best_iteration"]

print("Best iteration:", best_iteration)

# Explicitly restrict predictions to the best iteration.
iteration_range = (0, best_iteration + 1)

# ============================================================
# LOAD VALIDATION AND TEST DATA
# ============================================================

print("\nLoading datasets...")

validation = pd.read_csv(
    f"{DATA_DIR}/validation.csv"
)

test = pd.read_csv(
    f"{DATA_DIR}/test.csv"
)

X_val = validation[features]
y_val = validation["rain_event"].astype(int)

X_test = test[features]
y_test = test["rain_event"].astype(int)

print("Validation shape:", X_val.shape)
print("Test shape:", X_test.shape)

# ============================================================
# VALIDATION PREDICTIONS
# ============================================================

dval = xgb.DMatrix(
    X_val,
    feature_names=features
)

val_probabilities = model.predict(
    dval,
    iteration_range=iteration_range
)

# Select threshold using validation only.
threshold_results = []

for threshold in np.arange(0.1, 0.91, 0.05):

    val_predictions = (
        val_probabilities >= threshold
    ).astype(int)

    precision = precision_score(
        y_val,
        val_predictions,
        zero_division=0
    )

    recall = recall_score(
        y_val,
        val_predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_val,
        val_predictions,
        zero_division=0
    )

    threshold_results.append({
        "threshold": float(threshold),
        "precision": precision,
        "recall": recall,
        "f1": f1
    })

best_result = max(
    threshold_results,
    key=lambda item: item["f1"]
)

best_threshold = best_result["threshold"]

print("\n========== VALIDATION RESULTS ==========")

print(
    "PR-AUC:",
    round(average_precision_score(
        y_val, val_probabilities
    ), 5)
)

print(
    "ROC-AUC:",
    round(roc_auc_score(
        y_val, val_probabilities
    ), 5)
)

print("Best threshold:", best_threshold)
print("Precision:", round(best_result["precision"], 4))
print("Recall:", round(best_result["recall"], 4))
print("F1:", round(best_result["f1"], 4))

# ============================================================
# TEST PREDICTIONS
# ============================================================

print("\nGenerating test predictions...")

dtest = xgb.DMatrix(
    X_test,
    feature_names=features
)

test_probabilities = model.predict(
    dtest,
    iteration_range=iteration_range
)

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

# ============================================================
# TEST EVALUATION
# ============================================================

print("\n========== FINAL TEST PERFORMANCE ==========")

print(
    "PR-AUC:",
    round(average_precision_score(
        y_test, test_probabilities
    ), 5)
)

print(
    "ROC-AUC:",
    round(roc_auc_score(
        y_test, test_probabilities
    ), 5)
)

print(
    "Accuracy:",
    round(accuracy_score(
        y_test, test_predictions
    ), 5)
)

print(
    "Precision:",
    round(precision_score(
        y_test, test_predictions,
        zero_division=0
    ), 5)
)

print(
    "Recall:",
    round(recall_score(
        y_test, test_predictions,
        zero_division=0
    ), 5)
)

print(
    "F1:",
    round(f1_score(
        y_test, test_predictions,
        zero_division=0
    ), 5)
)

print("\nConfusion matrix:")
print(confusion_matrix(
    y_test,
    test_predictions
))

print("\nClassification report:")
print(classification_report(
    y_test,
    test_predictions,
    zero_division=0
))

# ============================================================
# PERSISTENCE BASELINE
# ============================================================

# Predict next-hour rainfall event using current-hour rainfall.
persistence_predictions = (
    test["precipitation"].to_numpy()
    >= RAIN_THRESHOLD
).astype(int)

print("\n========== PERSISTENCE BASELINE ==========")

print(
    "Precision:",
    round(precision_score(
        y_test, persistence_predictions,
        zero_division=0
    ), 5)
)

print(
    "Recall:",
    round(recall_score(
        y_test, persistence_predictions,
        zero_division=0
    ), 5)
)

print(
    "F1:",
    round(f1_score(
        y_test, persistence_predictions,
        zero_division=0
    ), 5)
)

print("\nPersistence confusion matrix:")
print(confusion_matrix(
    y_test,
    persistence_predictions
))

# ============================================================
# SAVE FINAL EVALUATION
# ============================================================

results = {
    "best_iteration": int(best_iteration),
    "threshold": float(best_threshold),
    "test_pr_auc": float(
        average_precision_score(y_test, test_probabilities)
    ),
    "test_roc_auc": float(
        roc_auc_score(y_test, test_probabilities)
    ),
    "test_precision": float(
        precision_score(y_test, test_predictions, zero_division=0)
    ),
    "test_recall": float(
        recall_score(y_test, test_predictions, zero_division=0)
    ),
    "test_f1": float(
        f1_score(y_test, test_predictions, zero_division=0)
    ),
    "persistence_f1": float(
        f1_score(y_test, persistence_predictions, zero_division=0)
    )
}

with open(
    f"{MODEL_DIR}/test_results.json",
    "w"
) as file:
    json.dump(results, file, indent=4)

print("\nTest results saved.")
print("\nRainfall classifier evaluation completed.")
