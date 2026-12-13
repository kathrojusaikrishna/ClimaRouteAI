
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

PREDICTIONS_FILE = (
    ROOT / "dataset/live/warangal_weather_predictions.csv"
)

CELLS_FILE = (
    ROOT / "dataset/live/warangal_unique_weather_cells.csv"
)

predictions = pd.read_csv(PREDICTIONS_FILE)
cells = pd.read_csv(CELLS_FILE)

# Normalize coordinates before joining
predictions["latitude"] = predictions["latitude"].round(5)
predictions["longitude"] = predictions["longitude"].round(5)

cells["returned_latitude"] = cells["returned_latitude"].round(5)
cells["returned_longitude"] = cells["returned_longitude"].round(5)

# Attach weather-cell IDs to predictions
df = predictions.merge(
    cells,
    left_on=["latitude", "longitude"],
    right_on=["returned_latitude", "returned_longitude"],
    how="left",
    validate="one_to_one"
)

print("\n========== JOIN VALIDATION ==========")
print("Prediction rows:", len(predictions))
print("Matched rows:", df["weather_cell_id"].notna().sum())
print("Unmatched rows:", df["weather_cell_id"].isna().sum())

if df["weather_cell_id"].isna().any():
    raise ValueError("Some predictions could not be matched to weather cells.")

# Compare weather conditions across cells
columns = [
    "comfort_score",
    "apparent_temperature",
    "wind_speed_10m",
    "wind_gusts_10m",
    "relative_humidity_2m",
    "precipitation",
    "rain_probability"
]

print("\n========== WEATHER CELL COMPARISON ==========")

summary = (
    df.groupby("weather_cell_id")[columns]
    .mean()
    .sort_values("comfort_score")
    .round(3)
)

print(summary.to_string())

print("\n========== COMFORT SCORE DISTRIBUTION ==========")

print(df["comfort_score"].describe().round(3))

print("\n========== COMPLETED ==========")
