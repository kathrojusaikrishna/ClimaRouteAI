
from comfort_scoring import calculate_comfort_score
import pandas as pd


# Example user preferences
user_preferences = {
    "preferred_temperature": 24.0,
    "cold_sensitivity": 0.8,
    "heat_sensitivity": 0.5,
    "rain_sensitivity": 0.9,
    "wind_gust_sensitivity": 0.5
}


# Three different weather conditions
weather_data = pd.DataFrame([
    {
        "apparent_temperature": 24,
        "precipitation": 0,
        "wind_gusts_10m": 10
    },
    {
        "apparent_temperature": 35,
        "precipitation": 5,
        "wind_gusts_10m": 35
    },
    {
        "apparent_temperature": 10,
        "precipitation": 0,
        "wind_gusts_10m": 45
    }
])


results = calculate_comfort_score(
    weather_data,
    user_preferences
)

print("\nPERSONALIZED COMFORT RESULTS")

print(
    results[
        [
            "apparent_temperature",
            "thermal_score",
            "rain_score",
            "wind_gust_score",
            "comfort_score"
        ]
    ].round(2).to_string(index=False)
)
