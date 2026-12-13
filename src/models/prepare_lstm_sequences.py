
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

DATA_PATH = "dataset/processed/weather_2024.csv"
OUTPUT_DIR = "dataset/processed/lstm"
MODEL_DIR = "models"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

FEATURES = [
    "temperature_2m",
    "apparent_temperature",
    "relative_humidity_2m",
    "wind_speed_10m",
    "wind_gusts_10m",
    "precipitation",
    "cloud_cover",
    "shortwave_radiation"
]

TARGET = "apparent_temperature"

# Load and sort data
df = pd.read_csv(DATA_PATH)
df["time"] = pd.to_datetime(df["time"], utc=True)
df = df.sort_values(["point_id", "time"]).reset_index(drop=True)

# Chronological splits
train = df[df["time"] < "2024-09-01"].copy()

validation = df[
    (df["time"] >= "2024-09-01") &
    (df["time"] < "2024-11-01")
].copy()

test = df[df["time"] >= "2024-11-01"].copy()

# Fit scalers ONLY on training observations
feature_scaler = StandardScaler()
target_scaler = StandardScaler()

feature_scaler.fit(train[FEATURES])
target_scaler.fit(train[[TARGET]])

# Save scalers for future inference
joblib.dump(
    feature_scaler,
    f"{MODEL_DIR}/lstm_feature_scaler.pkl"
)

joblib.dump(
    target_scaler,
    f"{MODEL_DIR}/lstm_target_scaler.pkl"
)

def prepare_split(data, name):
    X_list = []
    y_list = []

    for point_id, group in data.groupby("point_id", sort=False):

        group = group.sort_values("time")

        X = feature_scaler.transform(group[FEATURES])
        y = target_scaler.transform(group[[TARGET]])

        X_list.append(X.astype(np.float32))
        y_list.append(y.astype(np.float32))

    X_array = np.stack(X_list)
    y_array = np.stack(y_list)

    np.save(f"{OUTPUT_DIR}/{name}_X.npy", X_array)
    np.save(f"{OUTPUT_DIR}/{name}_y.npy", y_array)

    print(f"\n{name.upper()}")
    print("X shape:", X_array.shape)
    print("y shape:", y_array.shape)

    return X_array, y_array


X_train, y_train = prepare_split(train, "train")
X_val, y_val = prepare_split(validation, "validation")
X_test, y_test = prepare_split(test, "test")

print("\nSaved scaler files and normalized datasets.")

print("\nExpected input features:", len(FEATURES))
print("Number of geographical points:", len(X_train))
print("Training observations per point:", X_train.shape[1])
print("Validation observations per point:", X_val.shape[1])
print("Testing observations per point:", X_test.shape[1])
