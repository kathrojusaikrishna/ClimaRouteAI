
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = ROOT / "models/rainfall"

CLASSIFIER_PATH = MODEL_DIR / "rainfall_classifier.json"
REGRESSOR_PATH = MODEL_DIR / "rainfall_regressor.json"

FEATURES_PATH = MODEL_DIR / "rainfall_features.pkl"
THRESHOLD_PATH = MODEL_DIR / "pipeline_threshold.json"


# --------------------------------------------------
# LAZY MODEL LOADING
# --------------------------------------------------

_classifier = None
_regressor = None
_FEATURES = None
_THRESHOLD = None
_classifier_config = None
_regressor_config = None


def load_rainfall_models():

    global _classifier
    global _regressor
    global _FEATURES
    global _THRESHOLD
    global _classifier_config
    global _regressor_config

    if _classifier is None:

        print("Loading rainfall prediction models...")

        import xgboost as xgb

        _classifier = xgb.Booster()
        _classifier.load_model(CLASSIFIER_PATH)

        _regressor = xgb.Booster()
        _regressor.load_model(REGRESSOR_PATH)

        _FEATURES = joblib.load(FEATURES_PATH)

        with open(THRESHOLD_PATH) as f:
            threshold_config = json.load(f)

        _THRESHOLD = threshold_config["threshold"]

        with open(MODEL_DIR / "classifier_config.json") as f:
            _classifier_config = json.load(f)

        with open(MODEL_DIR / "regressor_validation_results.json") as f:
            _regressor_config = json.load(f)

        print("Rainfall prediction models loaded successfully.")

    return (
        _classifier,
        _regressor,
        _FEATURES,
        _THRESHOLD,
        _classifier_config,
        _regressor_config,
    )


# --------------------------------------------------
# FEATURE ENGINEERING
# --------------------------------------------------

def create_rainfall_features(weather, timestamp):

    """
    Generate the exact 22 features used during rainfall training.

    weather: dictionary containing observed weather at hour t.
    timestamp: timestamp corresponding to hour t.
    """

    timestamp = pd.Timestamp(timestamp)

    if timestamp.tzinfo is None:
        raise ValueError("Timestamp must include a timezone")

    timestamp = timestamp.tz_convert("UTC")

    required = [
        "temperature_2m",
        "apparent_temperature",
        "relative_humidity_2m",
        "wind_speed_10m",
        "wind_direction_10m",
        "wind_gusts_10m",
        "precipitation",
        "cloud_cover",
        "shortwave_radiation"
    ]

    missing = [
        key for key in required
        if key not in weather
    ]

    if missing:
        raise ValueError(f"Missing weather fields: {missing}")

    values = np.array(
        [weather[key] for key in required],
        dtype=float
    )

    if not np.isfinite(values).all():
        raise ValueError("Weather values must be finite")

    if weather["precipitation"] < 0:
        raise ValueError("Precipitation cannot be negative")

    if weather["wind_speed_10m"] < 0:
        raise ValueError("Wind speed cannot be negative")

    if weather["wind_gusts_10m"] < 0:
        raise ValueError("Wind gusts cannot be negative")

    row = dict(weather)

    # Temporal features
    row["hour"] = timestamp.hour
    row["month"] = timestamp.month
    row["day_of_year"] = timestamp.dayofyear
    row["day_of_week"] = timestamp.dayofweek

    # Daytime indicator
    row["is_daytime"] = int(
        row["shortwave_radiation"] > 0
    )

    # Rain indicators
    row["is_raining"] = int(
        row["precipitation"] > 0
    )

    row["is_heavy_rain"] = int(
        row["precipitation"] >= 7.5
    )

    # Interaction features
    row["temperature_wind_interaction"] = (
        row["temperature_2m"]
        * row["wind_speed_10m"]
    )

    row["temperature_humidity_interaction"] = (
        row["temperature_2m"]
        * row["relative_humidity_2m"]
    )

    # Cyclical time encoding
    row["hour_sin"] = np.sin(
        2 * np.pi * row["hour"] / 24
    )

    row["hour_cos"] = np.cos(
        2 * np.pi * row["hour"] / 24
    )

    row["month_sin"] = np.sin(
        2 * np.pi * row["month"] / 12
    )

    row["month_cos"] = np.cos(
        2 * np.pi * row["month"] / 12
    )

    return row


# --------------------------------------------------
# RAINFALL PREDICTION
# --------------------------------------------------

def predict_rainfall(weather, timestamp):

    """
    Predict next-hour rainfall using weather at hour t.
    """

    import xgboost as xgb

    (
        classifier,
        regressor,
        FEATURES,
        THRESHOLD,
        classifier_config,
        regressor_config,
    ) = load_rainfall_models()

    row = create_rainfall_features(
        weather,
        timestamp
    )

    X = pd.DataFrame(
        [[row[column] for column in FEATURES]],
        columns=FEATURES
    )

    dmatrix = xgb.DMatrix(
        X,
        feature_names=FEATURES
    )

    # Stage 1: rainfall probability
    probability = classifier.predict(
        dmatrix,
        iteration_range=(
            0,
            classifier_config["best_iteration"] + 1
        )
    )[0]

    # Stage 2: rainfall amount
    amount_log = regressor.predict(
        dmatrix,
        iteration_range=(
            0,
            regressor_config["best_iteration"] + 1
        )
    )[0]

    amount = max(
        0.0,
        float(np.expm1(amount_log))
    )

    is_rain_predicted = probability >= THRESHOLD

    predicted_amount = (
        amount if is_rain_predicted else 0.0
    )

    return {
        "rain_probability": float(probability),
        "rain_threshold": float(THRESHOLD),
        "rain_predicted": bool(is_rain_predicted),
        "predicted_precipitation_mm": predicted_amount
    }


# --------------------------------------------------
# LOCAL TESTING
# --------------------------------------------------

if __name__ == "__main__":

    sample_weather = {
        "temperature_2m": 27.0,
        "apparent_temperature": 28.0,
        "relative_humidity_2m": 75.0,
        "wind_speed_10m": 8.0,
        "wind_direction_10m": 180.0,
        "wind_gusts_10m": 15.0,
        "precipitation": 0.0,
        "cloud_cover": 40.0,
        "shortwave_radiation": 100.0
    }

    timestamp = "2024-11-02 00:00:00+00:00"

    result = predict_rainfall(
        sample_weather,
        timestamp
    )

    print("\n========== RAINFALL PREDICTION ==========")

    for key, value in result.items():
        print(f"{key}: {value}")

    print("\nRainfall inference completed.")
