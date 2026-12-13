
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FILE = (
    PROJECT_ROOT / "dataset" / "live" /
    "warangal_live_weather.csv"
)

df = pd.read_csv(FILE)

variables = [
    "temperature_2m",
    "apparent_temperature",
    "relative_humidity_2m",
    "wind_speed_10m",
    "wind_direction_10m",
    "wind_gusts_10m",
    "precipitation",
    "cloud_cover",
    "shortwave_radiation"
]

group_columns = [
    "returned_latitude",
    "returned_longitude",
    "time"
]

# Count distinct weather records for each forecast cell and hour
consistency = (
    df.groupby(group_columns)[variables]
    .nunique()
)

inconsistent = consistency[
    (consistency > 1).any(axis=1)
]

print("\n========== WEATHER CELL CONSISTENCY ==========")
print("Unique forecast cells:",
      df[["returned_latitude", "returned_longitude"]]
      .drop_duplicates().shape[0])

print("Cell-hour combinations:", len(consistency))
print("Inconsistent cell-hour combinations:", len(inconsistent))

if len(inconsistent):
    print("\nSample inconsistencies:")
    print(inconsistent.head(10))
else:
    print("\nAll requests resolving to the same forecast cell")
    print("have identical weather values.")

print("\n========== CHECK COMPLETED ==========")
