
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT / "dataset" / "live" /
    "warangal_live_weather.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT / "dataset" / "live" /
    "warangal_unique_weather_cells.csv"
)

df = pd.read_csv(INPUT_FILE)

# Group requests that resolved to the same forecast coordinates
unique_cells = (
    df[
        [
            "returned_latitude",
            "returned_longitude"
        ]
    ]
    .drop_duplicates()
    .reset_index(drop=True)
)

unique_cells.insert(
    0,
    "weather_cell_id",
    [f"weather_cell_{i:03d}" for i in range(len(unique_cells))]
)

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
unique_cells.to_csv(OUTPUT_FILE, index=False)

print("\n========== UNIQUE WEATHER CELLS ==========")
print("Original requests:", df["point_id"].nunique())
print("Unique weather cells:", len(unique_cells))
print("Saved to:", OUTPUT_FILE)

print("\nSample cells:")
print(unique_cells.head(10).to_string(index=False))
