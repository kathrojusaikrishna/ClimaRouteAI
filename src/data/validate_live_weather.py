
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT / "dataset/live/india_live_weather.csv"
)

df = pd.read_csv(DATA_PATH)

df["time"] = pd.to_datetime(
    df["time"],
    utc=True
)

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
]

print("\n========== LIVE DATA VALIDATION ==========")

print("Dataset shape:", df.shape)

print("Unique locations:", df["point_id"].nunique())

print("Total records:", len(df))

print("\nRecords per location:")
print(df.groupby("point_id").size().describe())

counts = df.groupby("point_id").size()

print("\nLocations with incorrect record count:",
      (counts != 24).sum())

hourly_gaps = 0

for point_id, group in df.groupby("point_id"):

    times = group.sort_values("time")["time"]

    if not times.diff().dropna().eq(
        pd.Timedelta(hours=1)
    ).all():
        hourly_gaps += 1

print("Locations with hourly gaps:", hourly_gaps)

print("Missing values:", df[FEATURES].isnull().sum().sum())

print("Duplicate records:",
      df.duplicated(["point_id", "time"]).sum())

print("Non-finite values:",
      (~df[FEATURES].apply(
          lambda col: pd.to_numeric(col, errors="coerce")
      ).apply(
          lambda col: col.map(lambda x: pd.notna(x) and abs(x) != float("inf"))
      )).sum().sum()
)

print("\nTime range:")
print(df["time"].min())
print(df["time"].max())

print("\n========== VALIDATION COMPLETED ==========")
