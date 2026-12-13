
import pandas as pd
import requests
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

GRID_FILE = PROJECT_ROOT / "dataset/raw/warangal_weather_grid.csv"
OUTPUT_FILE = PROJECT_ROOT / "dataset/live/warangal_live_weather.csv"

BASE_URL = "https://api.open-meteo.com/v1/forecast"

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

def fetch_weather(row):
    params = {
        "latitude": row["latitude"],
        "longitude": row["longitude"],
        "hourly": ",".join(VARIABLES),
        "past_days": 2,
        "forecast_days": 1,
        "timezone": "UTC",
        "wind_speed_unit": "kmh"
    }

    for attempt in range(3):
        try:
            response = requests.get(
                BASE_URL,
                params=params,
                timeout=30
            )
            response.raise_for_status()
            data = response.json()

            df = pd.DataFrame(data["hourly"])
            df["point_id"] = row["point_id"]
            df["requested_latitude"] = row["latitude"]
            df["requested_longitude"] = row["longitude"]
            df["returned_latitude"] = data["latitude"]
            df["returned_longitude"] = data["longitude"]

            return df

        except Exception as error:
            print(
                f"Attempt {attempt + 1} failed for "
                f"{row['point_id']}: {error}"
            )
            time.sleep(2 ** attempt)

    return None


def main():
    grid = pd.read_csv(GRID_FILE)

    results = []
    failed = []

    print("Fetching Warangal weather...")
    print("Total points:", len(grid))

    for index, row in grid.iterrows():
        result = fetch_weather(row)

        if result is not None:
            results.append(result)
        else:
            failed.append(row["point_id"])

        if (index + 1) % 10 == 0:
            print(f"Processed {index + 1}/{len(grid)} points")

        time.sleep(0.2)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    if results:
        combined = pd.concat(results, ignore_index=True)

        # Keep the latest 24 completed hourly records
        combined["time"] = pd.to_datetime(
            combined["time"], utc=True
        )

        latest_time = combined["time"].max()
        combined = combined[
            combined["time"] <= latest_time
        ]

        combined = (
            combined.sort_values("time")
            .groupby("point_id")
            .tail(24)
        )

        combined.to_csv(OUTPUT_FILE, index=False)

        print("\nSaved:", OUTPUT_FILE)
        print("Records:", len(combined))
        print("Locations:", combined["point_id"].nunique())

    print("Failed points:", len(failed))

    if failed:
        pd.DataFrame({"point_id": failed}).to_csv(
            PROJECT_ROOT / "dataset/live/warangal_failed_points.csv",
            index=False
        )


if __name__ == "__main__":
    main()
