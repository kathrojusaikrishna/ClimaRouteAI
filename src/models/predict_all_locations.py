
import sys
import pandas as pd

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.predict_next_hour_weather import (
    predict_next_hour_weather
)


LIVE_DATA_PATH = (
    PROJECT_ROOT / "dataset/live/india_live_weather.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT / "dataset/live/india_weather_predictions.csv"
)

FAILED_PATH = (
    PROJECT_ROOT / "dataset/live/failed_predictions.csv"
)


PREFERENCES = {
    "preferred_temperature": 25,
    "cold_sensitivity": 0.7,
    "heat_sensitivity": 0.6,
    "rain_sensitivity": 0.8,
    "wind_gust_sensitivity": 0.5,
}


def main():

    df = pd.read_csv(LIVE_DATA_PATH)

    df["time"] = pd.to_datetime(
        df["time"],
        utc=True
    )

    all_predictions = []
    failed_points = []

    locations = list(df.groupby("point_id"))

    print("Total locations:", len(locations))

    for index, (point_id, history) in enumerate(
        locations,
        start=1
    ):

        print(
            f"\n[{index}/{len(locations)}] "
            f"Predicting {point_id}"
        )

        try:

            history = history.sort_values("time")

            if len(history) != 24:
                raise ValueError(
                    f"Expected 24 records, got {len(history)}"
                )

            result = predict_next_hour_weather(
                history,
                PREFERENCES
            )

            weather = result["weather"]

            # Comfort model returns a DataFrame
            comfort_output = result["comfort_score"]

            if isinstance(comfort_output, pd.DataFrame):
                comfort_score = float(
                    comfort_output.iloc[0]["comfort_score"]
                )
            else:
                comfort_score = float(comfort_output)

            prediction = {
                "point_id": point_id,
                "latitude": float(history.iloc[-1]["latitude"]),
                "longitude": float(history.iloc[-1]["longitude"]),
                "forecast_time": result["forecast_time"],

                "apparent_temperature":
                    weather["apparent_temperature"],

                "wind_speed_10m":
                    weather["wind_speed_10m"],

                "wind_gusts_10m":
                    weather["wind_gusts_10m"],

                "relative_humidity_2m":
                    weather["relative_humidity_2m"],

                "precipitation":
                    weather["precipitation"],

                "rain_probability":
                    result["rain_probability"],

                "rain_predicted":
                    result["rain_predicted"],

                "comfort_score":
                    comfort_score,
            }

            all_predictions.append(prediction)

            print(
                f"Comfort score: {comfort_score:.2f}"
            )

        except Exception as error:

            print("Prediction failed:", error)

            failed_points.append({
                "point_id": point_id,
                "error": str(error)
            })

    # Save successful predictions
    if all_predictions:

        predictions_df = pd.DataFrame(
            all_predictions
        )

        predictions_df.to_csv(
            OUTPUT_PATH,
            index=False
        )

    # Save failures
    if failed_points:

        pd.DataFrame(failed_points).to_csv(
            FAILED_PATH,
            index=False
        )

    elif FAILED_PATH.exists():

        FAILED_PATH.unlink()

    print("\n========== INFERENCE SUMMARY ==========")

    print("Total locations:", len(locations))

    print("Successful predictions:", len(all_predictions))

    print("Failed predictions:", len(failed_points))

    if all_predictions:

        print(
            "Average comfort score:",
            round(
                predictions_df["comfort_score"].mean(),
                2
            )
        )

        print(
            "Minimum comfort score:",
            round(
                predictions_df["comfort_score"].min(),
                2
            )
        )

        print(
            "Maximum comfort score:",
            round(
                predictions_df["comfort_score"].max(),
                2
            )
        )

        print("\nSaved predictions to:")
        print(OUTPUT_PATH)

    if failed_points:
        print("\nFailed locations saved to:")
        print(FAILED_PATH)


if __name__ == "__main__":
    main()
