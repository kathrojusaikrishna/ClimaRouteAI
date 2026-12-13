
import requests
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_FILE = (
    PROJECT_ROOT
    / "reports"
    / "weather_resolution_test.csv"
)

BASE_URL = "https://api.open-meteo.com/v1/forecast"

# Small test region around Warangal.
CENTER_LAT = 17.98
CENTER_LON = 79.60

SPACINGS = [0.05, 0.025, 0.015]

LAT_FACTOR = 111.32
LON_FACTOR = 111.32 * np.cos(np.radians(CENTER_LAT))


def generate_points(spacing):

    points = []

    offsets = [-2, -1, 0, 1, 2]

    for i in offsets:
        for j in offsets:

            lat = CENTER_LAT + i * spacing
            lon = CENTER_LON + j * spacing

            points.append((lat, lon))

    return points


def fetch_returned_coordinates(points):

    latitudes = [p[0] for p in points]
    longitudes = [p[1] for p in points]

    response = requests.get(
        BASE_URL,
        params={
            "latitude": latitudes,
            "longitude": longitudes,
            "hourly": "temperature_2m",
            "forecast_days": 1,
            "timezone": "UTC"
        },
        timeout=60
    )

    response.raise_for_status()

    data = response.json()

    if isinstance(data, dict):
        data = [data]

    returned = []

    for item in data:

        returned.append({
            "returned_latitude": item["latitude"],
            "returned_longitude": item["longitude"]
        })

    return pd.DataFrame(returned).drop_duplicates()


def analyze_spacing(df):

    coords = df[
        ["returned_latitude", "returned_longitude"]
    ].to_numpy()

    metric_coords = np.column_stack([
        coords[:, 0] * LAT_FACTOR,
        coords[:, 1] * LON_FACTOR
    ])

    if len(metric_coords) < 2:
        return None

    distances = pdist(metric_coords)

    return {
        "unique_cells": len(df),
        "minimum_pair_distance_km": distances.min(),
        "mean_pair_distance_km": distances.mean()
    }


def main():

    results = []

    for spacing in SPACINGS:

        print(f"\nTesting spacing: {spacing} degrees")

        points = generate_points(spacing)

        returned = fetch_returned_coordinates(points)

        stats = analyze_spacing(returned)

        result = {
            "requested_spacing_degrees": spacing,
            "requested_points": len(points),
            **stats
        }

        results.append(result)

        print("Requested points:", len(points))
        print("Unique returned cells:", stats["unique_cells"])
        print(
            "Minimum returned spacing:",
            round(stats["minimum_pair_distance_km"], 3),
            "km"
        )

    result_df = pd.DataFrame(results)

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    result_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\n========== FINAL COMPARISON ==========")
    print(result_df.to_string(index=False))

    print("\nSaved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()

