
import os
import pandas as pd
import numpy as np

# ============================================================
# CONFIGURATION
# ============================================================

INPUT_PATH = "dataset/processed/weather_features_2024.csv"
OUTPUT_DIR = "dataset/processed/rainfall"

RAIN_THRESHOLD = 0.1

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Features observed at hour t.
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

TARGET = "precipitation"

# ============================================================
# LOAD DATA
# ============================================================

print("Loading weather dataset...")

df = pd.read_csv(INPUT_PATH)

df["time"] = pd.to_datetime(
    df["time"],
    utc=True
)

print("Original shape:", df.shape)

# ============================================================
# VALIDATE COLUMNS
# ============================================================

required_columns = (
    FEATURES
    + ["time", "point_id", TARGET]
)

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns: {missing_columns}"
    )

# ============================================================
# SORT BY LOCATION AND TIME
# ============================================================

df = df.sort_values(
    ["point_id", "time"]
).reset_index(drop=True)

# Check for duplicate location-time observations.
duplicates = df.duplicated(
    subset=["point_id", "time"]
).sum()

if duplicates:
    raise ValueError(
        f"Found {duplicates} duplicate location-time records."
    )

# ============================================================
# CREATE NEXT-HOUR TARGET
# ============================================================

print("\nCreating next-hour rainfall target...")

grouped = df.groupby("point_id", sort=False)

df["target_precipitation"] = (
    grouped[TARGET].shift(-1)
)

df["target_time"] = (
    grouped["time"].shift(-1)
)

# Ensure the next observation is exactly one hour later.
time_difference = (
    df["target_time"] - df["time"]
)

valid_next_hour = (
    time_difference == pd.Timedelta(hours=1)
)

df = df.loc[valid_next_hour].copy()

# Binary rainfall classification target.
df["rain_event"] = (
    df["target_precipitation"] >= RAIN_THRESHOLD
).astype("int8")

print("Prepared shape:", df.shape)

# ============================================================
# SELECT FEATURES AND TARGETS
# ============================================================

selected_columns = (
    ["time", "target_time", "point_id"]
    + FEATURES
    + ["target_precipitation", "rain_event"]
)

df = df[selected_columns].copy()

# Remove any rows with missing values.
df = df.dropna().reset_index(drop=True)

# ============================================================
# CHRONOLOGICAL TRAIN / VALIDATION / TEST SPLIT
# ============================================================

# Split using target_time, not input time.
# This ensures the prediction target belongs to the
# intended chronological period.

train = df[
    (df["target_time"] >= "2024-01-01")
    & (df["target_time"] < "2024-09-01")
].copy()

validation = df[
    (df["target_time"] >= "2024-09-01")
    & (df["target_time"] < "2024-11-01")
].copy()

test = df[
    (df["target_time"] >= "2024-11-01")
    & (df["target_time"] < "2025-01-01")
].copy()

# ============================================================
# SAVE DATASETS
# ============================================================

train.to_csv(
    f"{OUTPUT_DIR}/train.csv",
    index=False
)

validation.to_csv(
    f"{OUTPUT_DIR}/validation.csv",
    index=False
)

test.to_csv(
    f"{OUTPUT_DIR}/test.csv",
    index=False
)

# ============================================================
# DATASET SUMMARY
# ============================================================

def summarize(name, data):

    total = len(data)
    rainy = int(data["rain_event"].sum())
    non_rainy = total - rainy

    print(f"\n{name}")
    print("-" * 45)

    print("Shape:", data.shape)

    print("Locations:", data["point_id"].nunique())

    print("Rainy observations:", rainy)
    print("Non-rainy observations:", non_rainy)

    print(
        "Rain percentage:",
        round(rainy / total * 100, 2),
        "%"
    )

    print(
        "Date range:",
        data["target_time"].min(),
        "to",
        data["target_time"].max()
    )

    print(
        "Average rainfall:",
        round(data["target_precipitation"].mean(), 4),
        "mm"
    )

    print(
        "Maximum rainfall:",
        round(data["target_precipitation"].max(), 4),
        "mm"
    )


print("\n========== DATASET SUMMARY ==========")

summarize("TRAIN", train)
summarize("VALIDATION", validation)
summarize("TEST", test)

print("\nSaved datasets to:", OUTPUT_DIR)
print("\nRainfall dataset preparation completed.")
