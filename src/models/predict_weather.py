
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT / "models/lstm_multi_best.keras"
FEATURE_SCALER_PATH = ROOT / "models/lstm_feature_scaler.pkl"
TARGET_SCALER_PATH = ROOT / "models/lstm_multi_target_scaler.pkl"

DATA_PATH = ROOT / "dataset/processed/weather_2024.csv"

FEATURES = [
    "temperature_2m",
    "apparent_temperature",
    "relative_humidity_2m",
    "wind_speed_10m",
    "wind_gusts_10m",
    "precipitation",
    "cloud_cover",
    "shortwave_radiation"
]

TARGETS = [
    "apparent_temperature",
    "wind_speed_10m",
    "wind_gusts_10m",
    "precipitation",
    "relative_humidity_2m"
]

SEQUENCE_LENGTH = 24

# Models and scalers are loaded only when prediction is requested.
_model = None
_feature_scaler = None
_target_scaler = None


def load_weather_model():
    global _model, _feature_scaler, _target_scaler

    if _model is None:
        print("Loading weather forecasting model...")

        import tensorflow as tf

        _model = tf.keras.models.load_model(MODEL_PATH)
        _feature_scaler = joblib.load(FEATURE_SCALER_PATH)
        _target_scaler = joblib.load(TARGET_SCALER_PATH)

        print("Weather model loaded successfully.")

    return _model, _feature_scaler, _target_scaler


def predict_next_hour(weather_history):
    """
    Predict weather for the next hour using 24 hourly observations.
    """

    if not isinstance(weather_history, pd.DataFrame):
        raise TypeError("weather_history must be a DataFrame")

    if len(weather_history) != SEQUENCE_LENGTH:
        raise ValueError(
            "Exactly 24 hourly observations are required"
        )

    missing = [
        col for col in FEATURES
        if col not in weather_history.columns
    ]

    if missing:
        raise ValueError(f"Missing input features: {missing}")

    history = weather_history.copy()

    if "time" in history.columns:
        history["time"] = pd.to_datetime(
            history["time"],
            utc=True
        )

        history = history.sort_values("time")

        differences = history["time"].diff().dropna()

        if not (differences == pd.Timedelta(hours=1)).all():
            raise ValueError(
                "Weather observations must be consecutive hourly records"
            )

    if not np.isfinite(
        history[FEATURES].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Weather history contains NaN or infinite values."
        )

    # Load model artifacts only when prediction is requested.
    model, feature_scaler, target_scaler = load_weather_model()

    scaled = feature_scaler.transform(
        history[FEATURES]
    ).astype(np.float32)

    X = scaled.reshape(
        1,
        SEQUENCE_LENGTH,
        len(FEATURES)
    )

    prediction_scaled = model.predict(
        X,
        verbose=0
    )

    prediction = target_scaler.inverse_transform(
        prediction_scaled
    )[0]

    result = dict(zip(TARGETS, prediction))

    result["wind_speed_10m"] = max(
        0.0,
        float(result["wind_speed_10m"])
    )

    result["wind_gusts_10m"] = max(
        0.0,
        float(result["wind_gusts_10m"])
    )

    result["precipitation"] = max(
        0.0,
        float(result["precipitation"])
    )

    return result


if __name__ == "__main__":

    LIVE_DATA_PATH = "dataset/live/latest_weather_point.csv"

    history = pd.read_csv(LIVE_DATA_PATH)

    history["time"] = pd.to_datetime(
        history["time"],
        utc=True
    )

    result = predict_next_hour(history)

    print("\nPredicted next-hour weather:")

    for key, value in result.items():
        print(f"{key}: {value}")
