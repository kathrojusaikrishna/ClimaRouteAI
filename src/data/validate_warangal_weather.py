
import pandas as pd
import numpy as np
from pathlib import Path
from scipy.spatial import cKDTree

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FILE = (
    PROJECT_ROOT / "dataset" / "live" /
    "warangal_live_weather.csv"
)

df = pd.read_csv(FILE)

df["time"] = pd.to_datetime(df["time"], utc=True)

print("\n========== WARANGAL WEATHER VALIDATION ==========")

print("\n1. Dataset information")
print("Shape:", df.shape)
print("Unique requested points:", df["point_id"].nunique())
print("Unique returned coordinates:",
      df[["returned_latitude", "returned_longitude"]]
      .drop_duplicates().shape[0])

print("\n2. Records per location")
print(df.groupby("point_id").size().describe())

print("\n3. Missing values")
print(df.isnull().sum().sum())

print("\n4. Duplicate records")
print(df.duplicated(["point_id", "time"]).sum())

print("\n5. Actual forecast grid spacing")

coords = df[
    ["returned_latitude", "returned_longitude"]
].drop_duplicates().to_numpy()

if len(coords) > 1:
    tree = cKDTree(coords)
    distances, _ = tree.query(coords, k=2)

    # Approximate conversion to kilometres
    lat_km = distances[:, 1] * 111.0
    print("Nearest returned-coordinate distance (degrees):")
    print(pd.Series(distances[:, 1]).describe())

    print("Unique returned coordinate count:", len(coords))

print("\n6. Requested vs returned coordinates")
print(
    df[
        [
            "requested_latitude",
            "requested_longitude",
            "returned_latitude",
            "returned_longitude"
        ]
    ].drop_duplicates().head(15).to_string(index=False)
)

print("\n7. Time range")
print("Start:", df["time"].min())
print("End:", df["time"].max())

print("\n========== VALIDATION COMPLETED ==========")
