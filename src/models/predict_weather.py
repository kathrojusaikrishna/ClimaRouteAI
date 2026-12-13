
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf


ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT / "models/lstm_multi_best.keras"

FEATURE_SCALER_PATH = ROOT / "models/lstm_feature_scaler.pkl"

TARGET_SCALER_PATH = ROOT / "models/lstm_multi_target_scaler.pkl"

DATA_PATH = ROOT / "dataset/processed/weather_2024.csv"


# Exact feature order used during training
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


# Load artifacts
print("Loading weather forecasting model...")

model = tf.keras.models.load_model(MODEL_PATH)

feature_scaler = joblib.load(FEATURE_SCALER_PATH)

target_scaler = joblib.load(TARGET_SCALER_PATH)

print("Weather model loaded successfully.")


def predict_next_hour(weather_history):

    """
    Predict weather for the next hour.

    Parameters
    ----------
    weather_history : pandas.DataFrame

        Exactly 24 chronological hourly observations
        containing all eight input features.

    Returns
    -------
    dict
        Next-hour weather predictions in physical units.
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
        raise ValueError(
            f"Missing input features: {missing}"
        )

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


    if not np.isfinite(history[FEATURES].to_numpy(dtype=float)).all():
        raise ValueError("Weather history contains NaN or infinite values.")

    # Scale using the training feature scaler
    scaled = feature_scaler.transform(
    history[FEATURES]
    ).astype(np.float32)

    # Model input shape: (1, 24, 8)
    X = scaled.reshape(
        1,
        SEQUENCE_LENGTH,
        len(FEATURES)
    )

    # Predict normalized weather targets
    prediction_scaled = model.predict(
        X,
        verbose=0
    )

    # Convert predictions back to physical units
    prediction = target_scaler.inverse_transform(
        prediction_scaled
    )[0]

    result = dict(zip(TARGETS, prediction))

    # Apply physical constraints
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

    result["relative_humidity_2m"] = float(
        np.clip(
            result["relative_humidity_2m"],
            0,
            100
        )
    )

    result["apparent_temperature"] = float(
        result["apparent_temperature"]
    )

    return result


if __name__ == "__main__":

    # Historical inference test:
    # Use the first grid location and predict a known
    # next-hour observation from the held-out test period.

    df = pd.read_csv(DATA_PATH)

    df["time"] = pd.to_datetime(
        df["time"],
        utc=True
    )

    point_id = df["point_id"].iloc[0]

    location_data = (
        df[df["point_id"] == point_id]
        .sort_values("time")
        .reset_index(drop=True)
    )

    # First test-period target with 24 preceding observations
    target_index = 5856 + 1464 + 24

    history = location_data.iloc[
        target_index - SEQUENCE_LENGTH:target_index
    ].copy()

    actual = location_data.iloc[target_index]

    predictions = predict_next_hour(history)

    print("\n========== NEXT-HOUR WEATHER FORECAST ==========")

    print("Grid point:", point_id)

    print("Forecast time:", actual["time"])

    print("\nPredicted weather:")

    for name, value in predictions.items():
        print(f"{name}: {value:.4f}")

    print("\nActual weather:")

    for name in TARGETS:
        print(f"{name}: {actual[name]:.4f}")

    print("\nForecasting test completed.")
