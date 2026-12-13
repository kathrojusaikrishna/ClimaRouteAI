
import os
import numpy as np
import pandas as pd
import joblib

from sklearn.preprocessing import StandardScaler

DATA_PATH = "dataset/processed/weather_2024.csv"
OUTPUT_DIR = "dataset/processed/lstm"
MODEL_DIR = "models"

os.makedirs(OUTPUT_DIR, exist_ok=True)

TARGETS = [
    "apparent_temperature",
    "wind_speed_10m",
    "wind_gusts_10m",
    "precipitation",
    "relative_humidity_2m"
]

# Load dataset
df = pd.read_csv(DATA_PATH)

df["time"] = pd.to_datetime(df["time"], utc=True)

df = df.sort_values(
    ["point_id", "time"]
).reset_index(drop=True)

# Chronological split
train = df[df["time"] < "2024-09-01"].copy()

validation = df[
    (df["time"] >= "2024-09-01") &
    (df["time"] < "2024-11-01")
].copy()

test = df[df["time"] >= "2024-11-01"].copy()

# Fit target scaler using training data only
target_scaler = StandardScaler()

target_scaler.fit(train[TARGETS])

joblib.dump(
    target_scaler,
    f"{MODEL_DIR}/lstm_multi_target_scaler.pkl"
)

def prepare_targets(data, name):

    targets = []

    for point_id, group in data.groupby("point_id", sort=False):

        group = group.sort_values("time")

        scaled = target_scaler.transform(
            group[TARGETS]
        )

        targets.append(
            scaled.astype(np.float32)
        )

    targets = np.stack(targets)

    np.save(
        f"{OUTPUT_DIR}/{name}_y_multi.npy",
        targets
    )

    print(f"\n{name.upper()} target shape:", targets.shape)

    return targets


y_train = prepare_targets(train, "train")
y_val = prepare_targets(validation, "validation")
y_test = prepare_targets(test, "test")

print("\nTarget variables:", TARGETS)
print("Number of target variables:", len(TARGETS))

print("\nSaved multi-output targets and scaler.")
