
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.predict_next_hour_weather import (
    predict_next_hour_weather
)

INPUT_FILE = (
    PROJECT_ROOT / "dataset" / "live" /
    "warangal_live_weather.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT / "dataset" / "live" /
    "warangal_weather_predictions.csv"
)

PREFERENCES = {
    "preferred_temperature": 25,
    "cold_sensitivity": 0.7,
    "heat_sensitivity": 0.6,
    "rain_sensitivity": 0.8,
    "wind_gust_sensitivity": 0.5
}


def extract_comfort_score(value):
    if isinstance(value, pd.DataFrame):
        return float(value.iloc[0]["comfort_score"])

    if isinstance(value, pd.Series):
        return float(value["comfort_score"])

    return float(value)


def main():

    df = pd.read_csv(INPUT_FILE)
    df["time"] = pd.to_datetime(df["time"], utc=True)

    # Remove duplicate requests resolving to the same
    # forecast cell and timestamp.
    df = df.drop_duplicates(
        subset=[
            "returned_latitude",
            "returned_longitude",
            "time"
        ]
    )

    histories = df.groupby(
        ["returned_latitude", "returned_longitude"]
    )

    results = []
    failed = []

    print("Generating Warangal weather predictions...")
    print("Unique weather cells:", histories.ngroups)

    for (lat, lon), group in histories:

        group = group.sort_values("time").reset_index(drop=True)

        if len(group) != 24:
            print(f"Skipping ({lat}, {lon}): {len(group)} records")
            failed.append((lat, lon))
            continue

        try:
            prediction = predict_next_hour_weather(
                history=group,
                preferences=PREFERENCES
            )

            weather = prediction["weather"]

            score = extract_comfort_score(
                prediction["comfort_score"]
            )

            results.append({
                "latitude": lat,
                "longitude": lon,
                "forecast_time": prediction["forecast_time"],
                "apparent_temperature": weather["apparent_temperature"],
                "wind_speed_10m": weather["wind_speed_10m"],
                "wind_gusts_10m": weather["wind_gusts_10m"],
                "relative_humidity_2m": weather["relative_humidity_2m"],
                "precipitation": weather["precipitation"],
                "rain_probability": prediction["rain_probability"],
                "rain_predicted": prediction["rain_predicted"],
                "comfort_score": score
            })

        except Exception as error:
            print(f"Failed at ({lat}, {lon}): {error}")
            failed.append((lat, lon))

    if results:

        output = pd.DataFrame(results)

        OUTPUT_FILE.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        output.to_csv(OUTPUT_FILE, index=False)

        print("\n========== WARANGAL PREDICTIONS ==========")
        print("Successful predictions:", len(output))
        print("Failed predictions:", len(failed))

        print(
            "Average comfort:",
            round(output["comfort_score"].mean(), 2)
        )

        print(
            "Minimum comfort:",
            round(output["comfort_score"].min(), 2)
        )

        print(
            "Maximum comfort:",
            round(output["comfort_score"].max(), 2)
        )

        print("Saved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
