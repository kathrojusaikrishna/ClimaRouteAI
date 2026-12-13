import sys
from pathlib import Path

# Add project root to Python import path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.models.predict_weather import predict_next_hour
from src.models.predict_rainfall import predict_rainfall
from src.comfort.predict_comfort import predict_comfort


def predict_next_hour_weather(history, preferences):
    """
    Combine LSTM, rainfall XGBoost and personalized comfort predictions.

    history:
        DataFrame containing at least 24 chronological hourly records.

    preferences:
        Personalized comfort preferences.
    """

    if len(history) < 24:
        raise ValueError("At least 24 hours of weather history are required.")

    history = history.sort_values("time").tail(24).copy()

    # Current observed weather (time t)
    current = history.iloc[-1]

    current_weather = {
        "temperature_2m": float(current["temperature_2m"]),
        "apparent_temperature": float(current["apparent_temperature"]),
        "relative_humidity_2m": float(current["relative_humidity_2m"]),
        "wind_speed_10m": float(current["wind_speed_10m"]),
        "wind_direction_10m": float(current["wind_direction_10m"]),
        "wind_gusts_10m": float(current["wind_gusts_10m"]),
        "precipitation": float(current["precipitation"]),
        "cloud_cover": float(current["cloud_cover"]),
        "shortwave_radiation": float(current["shortwave_radiation"]),
    }

    timestamp = pd.Timestamp(current["time"])

    # 1. LSTM: next-hour weather prediction
    lstm_prediction = predict_next_hour(history)

    # 2. XGBoost: next-hour rainfall prediction
    rainfall_prediction = predict_rainfall(
        current_weather,
        timestamp
    )

    # 3. Combine predictions
    next_hour_weather = {
        "apparent_temperature": lstm_prediction["apparent_temperature"],
        "wind_speed_10m": lstm_prediction["wind_speed_10m"],
        "wind_gusts_10m": lstm_prediction["wind_gusts_10m"],
        "relative_humidity_2m": lstm_prediction["relative_humidity_2m"],
        "precipitation": rainfall_prediction[
            "predicted_precipitation_mm"
        ],
    }

    # 4. Personalized comfort prediction
    comfort_score = predict_comfort(
        next_hour_weather,
        preferences
    )

    return {
        "forecast_time": str(timestamp + pd.Timedelta(hours=1)),
        "weather": next_hour_weather,
        "rain_probability": rainfall_prediction["rain_probability"],
        "rain_predicted": rainfall_prediction["rain_predicted"],
        "comfort_score": comfort_score,
    }



if __name__ == "__main__":

    LIVE_DATA_PATH = (
        "dataset/live/latest_weather_point.csv"
    )

    history = pd.read_csv(LIVE_DATA_PATH)

    history["time"] = pd.to_datetime(
        history["time"],
        utc=True
    )

    preferences = {
        "preferred_temperature": 25,
        "cold_sensitivity": 0.7,
        "heat_sensitivity": 0.6,
        "rain_sensitivity": 0.8,
        "wind_gust_sensitivity": 0.5,
    }

    result = predict_next_hour_weather(
        history,
        preferences
    )

    print("\n========== CLIMAROUTE AI LIVE ==========")
    print("Forecast time:", result["forecast_time"])

    print("\nPredicted next-hour weather:")

    for key, value in result["weather"].items():
        print(f"{key}: {value}")

    print("\nRain probability:",
          result["rain_probability"])

    print("Rain predicted:",
          result["rain_predicted"])

    print("Personalized comfort score:")

    print(result["comfort_score"])
