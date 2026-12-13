
import requests
import pandas as pd

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Load filtered geographical grid
grid = pd.read_csv(
    ROOT / "dataset/raw/india_filtered_grid.csv"
)

# Select three geographically separated points
selected = grid.iloc[
    [0, len(grid) // 2, len(grid) - 1]
]

BASE_URL = "https://archive-api.open-meteo.com/v1/archive"

VARIABLES = [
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

all_data = []

for index, point in selected.iterrows():

    params = {
        "latitude": point["latitude"],
        "longitude": point["longitude"],
        "start_date": "2024-01-01",
        "end_date": "2024-01-07",
        "hourly": ",".join(VARIABLES),
        "timezone": "UTC",
        "wind_speed_unit": "kmh"
    }

    print(
        f"Fetching: {point['latitude']}, "
        f"{point['longitude']}"
    )

    response = requests.get(
        BASE_URL,
        params=params,
        timeout=60
    )

    response.raise_for_status()

    result = response.json()

    df = pd.DataFrame(result["hourly"])

    df["latitude"] = point["latitude"]
    df["longitude"] = point["longitude"]

    all_data.append(df)

# Combine results
test_df = pd.concat(
    all_data,
    ignore_index=True
)

# Save test dataset
output = ROOT / "dataset/raw/weather_test.csv"

test_df.to_csv(output, index=False)

print("\nAPI TEST COMPLETED")
print("Dataset shape:", test_df.shape)
print("Columns:", test_df.columns.tolist())

print("\nMissing values:")
print(test_df.isnull().sum())

print("\nSample records:")
print(test_df.head())

print("\nSaved:", output)
