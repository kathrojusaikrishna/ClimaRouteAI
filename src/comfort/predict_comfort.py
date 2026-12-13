
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT / "models/comfort_xgboost_combined.pkl"


# --------------------------------------------------
# LAZY MODEL LOADING
# --------------------------------------------------

_model = None
_FEATURES = None


def load_comfort_model():

    global _model
    global _FEATURES

    if _model is None:

        print("Loading personalized comfort model...")

        artifact = joblib.load(MODEL_PATH)

        _model = artifact["model"]
        _FEATURES = artifact["features"]

        print("Personalized comfort model loaded successfully.")

    return _model, _FEATURES


# --------------------------------------------------
# PREFERENCE VALIDATION
# --------------------------------------------------

def validate_preferences(preferences):

    required = [
        "preferred_temperature",
        "cold_sensitivity",
        "heat_sensitivity",
        "rain_sensitivity",
        "wind_gust_sensitivity"
    ]

    for key in required:

        if key not in preferences:
            raise ValueError(f"Missing preference: {key}")

    for key in required[1:]:

        value = preferences[key]

        if not 0 <= value <= 1:
            raise ValueError(
                f"{key} must be between 0 and 1"
            )


# --------------------------------------------------
# PERSONALIZED COMFORT PREDICTION
# --------------------------------------------------

def predict_comfort(weather, preferences):

    validate_preferences(preferences)

    # Accept either a dictionary or DataFrame
    if isinstance(weather, dict):
        weather = pd.DataFrame([weather])

    weather = weather.copy()

    required_weather = [
        "apparent_temperature",
        "precipitation",
        "wind_gusts_10m"
    ]

    for column in required_weather:

        if column not in weather.columns:
            raise ValueError(
                f"Missing weather feature: {column}"
            )

    if weather[required_weather].isnull().any().any():
        raise ValueError("Weather contains missing values")

    if not np.isfinite(
        weather[required_weather].to_numpy(dtype=float)
    ).all():
        raise ValueError("Weather contains non-finite values")

    if (weather["precipitation"] < 0).any():
        raise ValueError("Precipitation cannot be negative")

    if (weather["wind_gusts_10m"] < 0).any():
        raise ValueError("Wind gusts cannot be negative")

    # Add user preferences
    for key, value in preferences.items():
        weather[key] = value

    # Generate the same interaction features used during training
    weather["temperature_difference"] = (
        weather["apparent_temperature"]
        - weather["preferred_temperature"]
    )

    weather["cold_effect"] = (
        weather["cold_sensitivity"]
        * (-weather["temperature_difference"]).clip(lower=0)
    )

    weather["heat_effect"] = (
        weather["heat_sensitivity"]
        * weather["temperature_difference"].clip(lower=0)
    )

    # Load model only when prediction is requested
    model, FEATURES = load_comfort_model()

    # Preserve training feature order
    X = weather[FEATURES]

    predictions = model.predict(X)

    result = weather.copy()

    result["comfort_score"] = np.clip(
        predictions,
        0,
        100
    )

    return result


# --------------------------------------------------
# LOCAL TESTING
# --------------------------------------------------

if __name__ == "__main__":

    sample_weather = {
        "apparent_temperature": 27.5,
        "precipitation": 0.0,
        "wind_gusts_10m": 12.0
    }

    sample_preferences = {
        "preferred_temperature": 25.0,
        "cold_sensitivity": 0.7,
        "heat_sensitivity": 0.6,
        "rain_sensitivity": 0.8,
        "wind_gust_sensitivity": 0.5
    }

    result = predict_comfort(
        sample_weather,
        sample_preferences
    )

    print("\nPERSONALIZED COMFORT PREDICTION")
    print("-" * 40)

    print(
        f"Apparent temperature: "
        f"{sample_weather['apparent_temperature']} °C"
    )

    print(
        f"Predicted comfort score: "
        f"{result['comfort_score'].iloc[0]:.2f}/100"
    )
