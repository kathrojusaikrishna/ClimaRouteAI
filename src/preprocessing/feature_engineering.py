from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "dataset/processed/weather_2024.csv"
OUTPUT_FILE = ROOT / "dataset/processed/weather_features_2024.csv"

df = pd.read_csv(INPUT_FILE)

# Convert time to datetime
df["time"] = pd.to_datetime(df["time"], utc=True)

# Temporal features
df["hour"] = df["time"].dt.hour
df["month"] = df["time"].dt.month
df["day_of_year"] = df["time"].dt.dayofyear
df["day_of_week"] = df["time"].dt.dayofweek

# Daytime indicator based on shortwave radiation
df["is_daytime"] = (
    df["shortwave_radiation"] > 0
).astype(int)

# Rain indicators
df["is_raining"] = (
    df["precipitation"] > 0
).astype(int)

df["is_heavy_rain"] = (
    df["precipitation"] >= 7.5
).astype(int)

# Temperature and wind interaction
df["temperature_wind_interaction"] = (
    df["temperature_2m"] * df["wind_speed_10m"]
)

# Temperature and humidity interaction
df["temperature_humidity_interaction"] = (
    df["temperature_2m"] * df["relative_humidity_2m"]
)

# Cyclical time encoding
df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

# Save
df.to_csv(OUTPUT_FILE, index=False)

print("Feature engineering completed!")
print("Shape:", df.shape)
print("\nNew columns:")
print(df.columns.tolist())
print("\nMissing values:", df.isnull().sum().sum())
print("\nSaved to:", OUTPUT_FILE)