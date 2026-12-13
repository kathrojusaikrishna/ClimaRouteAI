
import time
import requests
import pandas as pd

from pathlib import Path


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

GRID_PATH = PROJECT_ROOT / "dataset/raw/india_filtered_grid.csv"
OUTPUT_PATH = PROJECT_ROOT / "dataset/live/india_live_weather.csv"

API_URL = "https://api.open-meteo.com/v1/forecast"

BATCH_SIZE = 10
MAX_RETRIES = 3
REQUEST_DELAY = 1

WEATHER_FEATURES = [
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


def fetch_batch(batch):

    latitudes = ",".join(
        str(float(row.latitude))
        for row in batch.itertuples()
    )

    longitudes = ",".join(
        str(float(row.longitude))
        for row in batch.itertuples()
    )

    params = {
        "latitude": latitudes,
        "longitude": longitudes,
        "hourly": ",".join(WEATHER_FEATURES),
        "past_days": 2,
        "forecast_days": 1,
        "timezone": "UTC",
        "wind_speed_unit": "kmh",
    }

    for attempt in range(MAX_RETRIES):

        try:
            response = requests.get(
                API_URL,
                params=params,
                timeout=60
            )

            response.raise_for_status()

            data = response.json()

            # Multiple coordinates return multiple responses
            if isinstance(data, dict):
                data = [data]

            if len(data) != len(batch):
                raise ValueError(
                    "API response count does not match batch size."
                )

            return data

        except Exception as error:

            print(
                f"Request failed: {error} "
                f"(attempt {attempt + 1}/{MAX_RETRIES})"
            )

            if attempt == MAX_RETRIES - 1:
                raise

            time.sleep(2 ** attempt)


def process_location(data, point_id, latitude, longitude):

    hourly_df = pd.DataFrame(data["hourly"])

    hourly_df["time"] = pd.to_datetime(
        hourly_df["time"],
        utc=True
    )

    current_hour = pd.Timestamp.now(
        tz="UTC"
    ).floor("h")

    hourly_df = hourly_df[
        hourly_df["time"] <= current_hour
    ].copy()

    hourly_df = hourly_df.sort_values("time").tail(24)

    if len(hourly_df) != 24:
        raise ValueError(
            f"{point_id}: Expected 24 records, "
            f"received {len(hourly_df)}"
        )

    if hourly_df["time"].diff().dropna().ne(
        pd.Timedelta(hours=1)
    ).any():
        raise ValueError(
            f"{point_id}: Hourly timestamps are not consecutive."
        )

    if hourly_df[WEATHER_FEATURES].isnull().any().any():
        raise ValueError(
            f"{point_id}: Missing weather values."
        )

    hourly_df["point_id"] = point_id
    hourly_df["latitude"] = latitude
    hourly_df["longitude"] = longitude

    return hourly_df[
        [
            "time",
            *WEATHER_FEATURES,
            "point_id",
            "latitude",
            "longitude",
        ]
    ]


def main():

    grid = pd.read_csv(GRID_PATH)

    print("Total grid points:", len(grid))

    all_weather = []
    failed_points = []

    total_batches = (
        len(grid) + BATCH_SIZE - 1
    ) // BATCH_SIZE

    for batch_number, start in enumerate(
        range(0, len(grid), BATCH_SIZE),
        start=1
    ):

        batch = grid.iloc[
            start:start + BATCH_SIZE
        ]

        print(
            f"\nProcessing batch "
            f"{batch_number}/{total_batches}"
        )

        try:
            responses = fetch_batch(batch)

            for index, (_, location) in enumerate(
                batch.iterrows()
            ):

                point_id = f"point_{start + index:04d}"

                latitude = float(location["latitude"])
                longitude = float(location["longitude"])

                try:
                    weather_df = process_location(
                        responses[index],
                        point_id,
                        latitude,
                        longitude
                    )

                    all_weather.append(weather_df)

                    print(
                        f"  Success: {point_id} "
                        f"({latitude}, {longitude})"
                    )

                except Exception as error:

                    failed_points.append({
                        "point_id": point_id,
                        "latitude": latitude,
                        "longitude": longitude,
                        "error": str(error),
                    })

                    print(
                        f"  Failed: {point_id}: {error}"
                    )

        except Exception as error:

            for index, (_, location) in enumerate(
                batch.iterrows()
            ):

                failed_points.append({
                    "point_id": f"point_{start + index:04d}",
                    "latitude": float(location["latitude"]),
                    "longitude": float(location["longitude"]),
                    "error": str(error),
                })

        time.sleep(REQUEST_DELAY)

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if all_weather:

        final_df = pd.concat(
            all_weather,
            ignore_index=True
        )

        final_df.to_csv(
            OUTPUT_PATH,
            index=False
        )

        print("\n========== INGESTION SUMMARY ==========")

        print("Successful locations:",
              final_df["point_id"].nunique())

        print("Total records:", len(final_df))

        print("Expected records:",
              len(grid) * 24)

        print("Date range:")
        print(final_df["time"].min())
        print(final_df["time"].max())

        print("Saved to:", OUTPUT_PATH)

    else:
        print("No weather data was successfully collected.")

    print("Failed locations:", len(failed_points))

    if failed_points:

        failed_df = pd.DataFrame(failed_points)

        failed_path = (
            PROJECT_ROOT
            / "dataset/live/failed_weather_points.csv"
        )

        failed_df.to_csv(
            failed_path,
            index=False
        )

        print("Failed points saved to:", failed_path)


if __name__ == "__main__":
    main()
