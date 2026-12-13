
import requests
import pandas as pd

BASE_URL = "https://archive-api.open-meteo.com/v1/archive"

# Include Warangal and three geographically separated points
locations = [
    {"name": "Warangal", "lat": 17.9689, "lon": 79.5941},
    {"name": "Southern India", "lat": 9, "lon": 77},
    {"name": "Western India", "lat": 24, "lon": 71},
    {"name": "Northern India", "lat": 36, "lon": 76}
]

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

params = {
    "latitude": ",".join(str(x["lat"]) for x in locations),
    "longitude": ",".join(str(x["lon"]) for x in locations),
    "start_date": "2024-01-01",
    "end_date": "2024-01-07",
    "hourly": ",".join(variables),
    "timezone": "UTC",
    "wind_speed_unit": "kmh"
}

response = requests.get(
    BASE_URL,
    params=params,
    timeout=90
)

response.raise_for_status()

results = response.json()

# Multiple-location response
if isinstance(results, dict):
    results = [results]

all_data = []

for requested, result in zip(locations, results):

    hourly = pd.DataFrame(result["hourly"])

    hourly["city"] = requested["name"]

    hourly["requested_latitude"] = requested["lat"]
    hourly["requested_longitude"] = requested["lon"]

    hourly["returned_latitude"] = result["latitude"]
    hourly["returned_longitude"] = result["longitude"]

    all_data.append(hourly)

final_df = pd.concat(
    all_data,
    ignore_index=True
)

final_df.to_csv(
    "dataset/raw/batch_weather_test.csv",
    index=False
)

print("BATCH TEST SUCCESSFUL")
print("Dataset shape:", final_df.shape)

print("\nRecords per location:")
print(final_df.groupby("city").size())

print("\nMissing values:")
print(final_df.isnull().sum())

print("\nReturned coordinates:")
print(
    final_df[
        ["city", "returned_latitude", "returned_longitude"]
    ].drop_duplicates()
)

