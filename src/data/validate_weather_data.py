
import pandas as pd
import numpy as np

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "dataset/raw/grid_weather"

files = sorted(DATA_DIR.glob("point_*.csv"))

if not files:
    raise FileNotFoundError("No weather CSV files found!")

# =====================================
# LOAD DATA
# =====================================

dataframes = []

for file in files:

    df = pd.read_csv(file)

    df["time"] = pd.to_datetime(
        df["time"],
        utc=True
    )

    dataframes.append(df)

df = pd.concat(
    dataframes,
    ignore_index=True
)

# =====================================
# BASIC INFORMATION
# =====================================

print("\n========== DATASET OVERVIEW ==========")

print("Total files:", len(files))
print("Dataset shape:", df.shape)

print("Unique requested points:",
      df["point_id"].nunique())

print("Date range:",
      df["time"].min(),
      "to",
      df["time"].max())

# =====================================
# MISSING VALUES
# =====================================

print("\n========== MISSING VALUES ==========")

print(df.isnull().sum())

# =====================================
# DUPLICATE CHECK
# =====================================

print("\n========== DUPLICATE CHECK ==========")

duplicates = df.duplicated(
    subset=["point_id", "time"]
).sum()

print("Duplicate observations:", duplicates)

# =====================================
# UNIQUE WEATHER GRID CELLS
# =====================================

print("\n========== SPATIAL VALIDATION ==========")

unique_cells = df[
    ["returned_latitude", "returned_longitude"]
].drop_duplicates()

print("Requested points:", df["point_id"].nunique())
print("Unique returned weather cells:", len(unique_cells))

print("\nReturned coordinate mapping:")

mapping = df.groupby("point_id").agg(
    requested_latitude=("requested_latitude", "first"),
    requested_longitude=("requested_longitude", "first"),
    returned_latitude=("returned_latitude", "first"),
    returned_longitude=("returned_longitude", "first")
)

print(mapping.to_string())

# =====================================
# HOURLY CONTINUITY
# =====================================

print("\n========== TIME CONTINUITY ==========")

for point_id, group in df.groupby("point_id"):

    timestamps = group["time"].sort_values()

    gaps = timestamps.diff().dropna()

    missing_hours = (
        gaps.dt.total_seconds() / 3600
    )

    print(
        f"Point {point_id}: "
        f"{len(group)} records, "
        f"largest interval = "
        f"{missing_hours.max() if len(missing_hours) else 0} hours"
    )

# =====================================
# WEATHER STATISTICS
# =====================================

weather_columns = [
    "temperature_2m",
    "apparent_temperature",
    "relative_humidity_2m",
    "wind_speed_10m",
    "wind_gusts_10m",
    "precipitation",
    "cloud_cover",
    "shortwave_radiation"
]

print("\n========== WEATHER STATISTICS ==========")

print(
    df[weather_columns].describe().round(2)
)

# =====================================
# SAVE COMBINED DATASET
# =====================================

output = ROOT / "dataset/processed/weather_sample.csv"

output.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(output, index=False)

print("\nValidation completed!")
print("Saved:", output)
