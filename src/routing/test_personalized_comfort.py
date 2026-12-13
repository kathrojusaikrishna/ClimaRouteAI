
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.comfort.predict_comfort import predict_comfort

FILE = ROOT / "dataset/live/warangal_weather_predictions.csv"

weather = pd.read_csv(FILE)

profiles = {
    "Cold Sensitive": {
        "preferred_temperature": 27,
        "cold_sensitivity": 0.95,
        "heat_sensitivity": 0.2,
        "rain_sensitivity": 0.8,
        "wind_gust_sensitivity": 0.5
    },

    "Heat Sensitive": {
        "preferred_temperature": 21,
        "cold_sensitivity": 0.2,
        "heat_sensitivity": 0.95,
        "rain_sensitivity": 0.8,
        "wind_gust_sensitivity": 0.5
    },

    "Wind Sensitive": {
        "preferred_temperature": 25,
        "cold_sensitivity": 0.5,
        "heat_sensitivity": 0.5,
        "rain_sensitivity": 0.8,
        "wind_gust_sensitivity": 0.95
    }
}

print("\n========== PERSONALIZED COMFORT TEST ==========")

for profile_name, preferences in profiles.items():

    scores = []

    for _, row in weather.iterrows():

        weather_input = {
            "apparent_temperature": row["apparent_temperature"],
            "precipitation": row["precipitation"],
            "wind_gusts_10m": row["wind_gusts_10m"]
        }

        result = predict_comfort(weather_input, preferences)

        if isinstance(result, pd.DataFrame):
            score = result.iloc[0]["comfort_score"]
        elif isinstance(result, pd.Series):
            score = result["comfort_score"]
        else:
            score = result

        scores.append(float(score))

    print(f"\n{profile_name}")
    print("Average comfort:", round(sum(scores) / len(scores), 3))
    print("Minimum comfort:", round(min(scores), 3))
    print("Maximum comfort:", round(max(scores), 3))

print("\n========== COMPLETED ==========")
