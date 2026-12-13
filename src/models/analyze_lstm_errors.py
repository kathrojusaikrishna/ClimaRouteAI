
import os
import numpy as np
import pandas as pd
import tensorflow as tf
import joblib

from sklearn.metrics import mean_absolute_error, mean_squared_error

DATA_PATH = "dataset/processed/weather_2024.csv"
DATA_DIR = "dataset/processed/lstm"
OUTPUT_DIR = "dataset/processed/lstm_analysis"

SEQUENCE_LENGTH = 24
BATCH_SIZE = 256

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load test arrays
X_test = np.load(f"{DATA_DIR}/test_X.npy")
y_test = np.load(f"{DATA_DIR}/test_y.npy")

# Load model and scaler
model = tf.keras.models.load_model(
    "models/lstm_weather_best.keras"
)

target_scaler = joblib.load(
    "models/lstm_target_scaler.pkl"
)

# Recover location IDs in the same order as the prepared arrays
df = pd.read_csv(DATA_PATH)
df["time"] = pd.to_datetime(df["time"], utc=True)

test_df = df[df["time"] >= "2024-11-01"]

point_ids = (
    test_df.sort_values(["point_id", "time"])
    ["point_id"]
    .drop_duplicates()
    .tolist()
)

assert len(point_ids) == X_test.shape[0]

all_predictions = []
all_actual = []
all_persistence = []
all_point_ids = []

# Predict separately for every location
for i, point_id in enumerate(point_ids):

    dummy_targets = np.zeros(
        len(X_test[i]) - SEQUENCE_LENGTH,
        dtype=np.float32
    )

    ds = tf.keras.utils.timeseries_dataset_from_array(
        data=X_test[i],
        targets=dummy_targets,
        sequence_length=SEQUENCE_LENGTH,
        sequence_stride=1,
        shuffle=False,
        batch_size=BATCH_SIZE
    )

    ds = ds.map(lambda x, y: x)

    predictions_scaled = model.predict(ds, verbose=0)

    actual_scaled = y_test[
        i, SEQUENCE_LENGTH:, :
    ]

    persistence_scaled = X_test[
        i, SEQUENCE_LENGTH - 1:-1, 1
    ].reshape(-1, 1)

    assert len(predictions_scaled) == 1440
    assert len(actual_scaled) == 1440

    all_predictions.append(predictions_scaled)
    all_actual.append(actual_scaled)
    all_persistence.append(persistence_scaled)

    all_point_ids.extend([point_id] * 1440)

# Combine results
predictions = target_scaler.inverse_transform(
    np.concatenate(all_predictions)
).flatten()

actual = target_scaler.inverse_transform(
    np.concatenate(all_actual)
).flatten()

persistence = target_scaler.inverse_transform(
    np.concatenate(all_persistence)
).flatten()

# Create detailed prediction dataframe
results = pd.DataFrame({
    "point_id": all_point_ids,
    "actual": actual,
    "predicted": predictions,
    "persistence": persistence
})

results["error"] = results["predicted"] - results["actual"]
results["absolute_error"] = results["error"].abs()

results["persistence_error"] = (
    results["persistence"] - results["actual"]
)

results["persistence_absolute_error"] = (
    results["persistence_error"].abs()
)

# Save individual predictions
results.to_csv(
    f"{OUTPUT_DIR}/test_predictions.csv",
    index=False
)

# 1. Overall error analysis
print("\n========== OVERALL PERFORMANCE ==========")

print("Total predictions:", len(results))

print(
    "LSTM MAE:",
    mean_absolute_error(actual, predictions)
)

print(
    "LSTM RMSE:",
    np.sqrt(mean_squared_error(actual, predictions))
)

print(
    "Mean signed error:",
    results["error"].mean()
)

print(
    "Maximum absolute error:",
    results["absolute_error"].max()
)

print(
    "90th percentile absolute error:",
    results["absolute_error"].quantile(0.90)
)

# 2. Error distribution
print("\n========== ERROR DISTRIBUTION ==========")

print(results["absolute_error"].describe())

# 3. Performance by geographical location
location_results = (
    results.groupby("point_id")
    .agg(
        lstm_mae=("absolute_error", "mean"),
        lstm_rmse=("error", lambda x: np.sqrt(np.mean(x ** 2))),
        persistence_mae=("persistence_absolute_error", "mean"),
        mean_temperature=("actual", "mean"),
        prediction_count=("actual", "count")
    )
    .reset_index()
)

location_results["improvement_percent"] = (
    (
        location_results["persistence_mae"]
        - location_results["lstm_mae"]
    )
    / location_results["persistence_mae"]
) * 100

location_results.to_csv(
    f"{OUTPUT_DIR}/location_performance.csv",
    index=False
)

print("\n========== BEST 10 LOCATIONS ==========")

print(
    location_results.nsmallest(10, "lstm_mae")
    .to_string(index=False)
)

print("\n========== WORST 10 LOCATIONS ==========")

print(
    location_results.nlargest(10, "lstm_mae")
    .to_string(index=False)
)

print("\nLocations where LSTM beats persistence:",
      (location_results["improvement_percent"] > 0).sum())

# 4. Performance by actual apparent temperature
results["temperature_range"] = pd.cut(
    results["actual"],
    bins=[-np.inf, 10, 15, 20, 25, 30, 35, np.inf],
    labels=[
        "Below 10",
        "10-15",
        "15-20",
        "20-25",
        "25-30",
        "30-35",
        "Above 35"
    ]
)

temperature_results = (
    results.groupby("temperature_range", observed=True)
    .agg(
        lstm_mae=("absolute_error", "mean"),
        persistence_mae=("persistence_absolute_error", "mean"),
        samples=("actual", "count")
    )
    .reset_index()
)

print("\n========== TEMPERATURE-WISE PERFORMANCE ==========")

print(temperature_results.to_string(index=False))

temperature_results.to_csv(
    f"{OUTPUT_DIR}/temperature_performance.csv",
    index=False
)

print("\nAnalysis completed.")
print("Results saved in:", OUTPUT_DIR)
