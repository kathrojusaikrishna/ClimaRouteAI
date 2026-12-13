
import sys
from pathlib import Path

import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.comfort.predict_comfort import predict_comfort

WEATHER_PATH = PROJECT_ROOT / "dataset/live/warangal_weather_predictions.csv"

PROFILES = {
    "COLD SENSITIVE": {
        "preferred_temperature": 27,
        "cold_sensitivity": 0.95,
        "heat_sensitivity": 0.2,
        "rain_sensitivity": 0.8,
        "wind_gust_sensitivity": 0.5,
    },
    "HEAT SENSITIVE": {
        "preferred_temperature": 21,
        "cold_sensitivity": 0.2,
        "heat_sensitivity": 0.95,
        "rain_sensitivity": 0.8,
        "wind_gust_sensitivity": 0.5,
    },
    "WIND SENSITIVE": {
        "preferred_temperature": 25,
        "cold_sensitivity": 0.5,
        "heat_sensitivity": 0.5,
        "rain_sensitivity": 0.8,
        "wind_gust_sensitivity": 0.95,
    },
}


def get_score(result):
    if isinstance(result, pd.DataFrame):
        return float(result.iloc[0]["comfort_score"])
    if isinstance(result, pd.Series):
        return float(result["comfort_score"])
    if isinstance(result, dict):
        return float(result["comfort_score"])
    return float(result)


weather = pd.read_csv(WEATHER_PATH)

print("\n========== SPATIAL COMFORT VARIATION ==========")
print("Weather cells:", len(weather))

for name, preferences in PROFILES.items():

    scores = []

    for _, row in weather.iterrows():

        weather_data = {
            "apparent_temperature": row["apparent_temperature"],
            "precipitation": row["precipitation"],
            "wind_gusts_10m": row["wind_gusts_10m"],
        }

        score = get_score(
            predict_comfort(weather_data, preferences)
        )

        scores.append(score)

    scores = np.array(scores)

    print(f"\n========== {name} ==========")
    print(f"Minimum: {scores.min():.3f}")
    print(f"Maximum: {scores.max():.3f}")
    print(f"Mean: {scores.mean():.3f}")
    print(f"Standard deviation: {scores.std():.3f}")
    print(f"Spatial comfort range: {scores.max()-scores.min():.3f}")

    print("\nBest 5 weather cells:")
    print(
        weather.assign(comfort_score=scores)
        .nlargest(5, "comfort_score")[
            ["latitude", "longitude", "comfort_score"]
        ].round(3).to_string(index=False)
    )

    print("\nWorst 5 weather cells:")
    print(
        weather.assign(comfort_score=scores)
        .nsmallest(5, "comfort_score")[
            ["latitude", "longitude", "comfort_score"]
        ].round(3).to_string(index=False)
    )

print("\n========== COMPLETED ==========")
