
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.comfort.predict_comfort import predict_comfort

weather = pd.read_csv(
    ROOT / "dataset/live/warangal_weather_predictions.csv"
)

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

for name, preferences in profiles.items():

    records = []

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

        records.append({
            "latitude": row["latitude"],
            "longitude": row["longitude"],
            "comfort_score": float(score)
        })

    result_df = pd.DataFrame(records)

    print(f"\n========== {name.upper()} ==========")

    print("\nTOP 5 COMFORTABLE CELLS")
    print(
        result_df.nlargest(5, "comfort_score")
        .round(3).to_string(index=False)
    )

    print("\nBOTTOM 5 COMFORTABLE CELLS")
    print(
        result_df.nsmallest(5, "comfort_score")
        .round(3).to_string(index=False)
    )

print("\n========== COMPLETED ==========")
