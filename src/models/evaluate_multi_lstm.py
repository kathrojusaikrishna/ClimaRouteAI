
import numpy as np
import tensorflow as tf
import joblib

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# ============================================================
# CONFIGURATION
# ============================================================

DATA_DIR = "dataset/processed/lstm"

SEQUENCE_LENGTH = 24
BATCH_SIZE = 256

TARGETS = [
    "apparent_temperature",
    "wind_speed_10m",
    "wind_gusts_10m",
    "precipitation",
    "relative_humidity_2m"
]

UNITS = ["°C", "km/h", "km/h", "mm", "%"]

# Input feature indices:
# temperature_2m          = 0
# apparent_temperature    = 1
# relative_humidity_2m    = 2
# wind_speed_10m          = 3
# wind_gusts_10m          = 4
# precipitation           = 5
# cloud_cover             = 6
# shortwave_radiation     = 7

TARGET_FEATURE_INDICES = [1, 3, 4, 5, 2]


# ============================================================
# LOAD DATA, MODEL AND SCALERS
# ============================================================

print("Loading test data...")

X_test = np.load(f"{DATA_DIR}/test_X.npy")
y_test = np.load(f"{DATA_DIR}/test_y_multi.npy")

print("X_test shape:", X_test.shape)
print("y_test shape:", y_test.shape)

print("\nLoading trained model...")

model = tf.keras.models.load_model(
    "models/lstm_multi_best.keras"
)

target_scaler = joblib.load(
    "models/lstm_multi_target_scaler.pkl"
)

feature_scaler = joblib.load(
    "models/lstm_feature_scaler.pkl"
)


# ============================================================
# GENERATE PREDICTIONS LOCATION-WISE
# ============================================================

all_predictions = []
all_actual = []
all_persistence = []

print("\nGenerating predictions...")

for i in range(X_test.shape[0]):

    dummy_targets = np.zeros(
        len(X_test[i]) - SEQUENCE_LENGTH,
        dtype=np.float32
    )

    ds = tf.keras.utils.timeseries_dataset_from_array(
        data=X_test[i],
        targets=dummy_targets,
        sequence_length=SEQUENCE_LENGTH,
        sequence_stride=1,
        shuffle=False,
        batch_size=BATCH_SIZE
    )

    ds = ds.map(lambda x, y: x)

    predictions_scaled = model.predict(
        ds,
        verbose=0
    )

    actual_scaled = y_test[
        i, SEQUENCE_LENGTH:, :
    ]

    # Previous-hour values for the persistence baseline.
    # Shape: (1440, 5)
    persistence_scaled = X_test[
        i,
        SEQUENCE_LENGTH - 1:-1,
        :
    ][:, TARGET_FEATURE_INDICES]

    assert len(predictions_scaled) == 1440
    assert len(actual_scaled) == 1440
    assert len(persistence_scaled) == 1440

    all_predictions.append(predictions_scaled)
    all_actual.append(actual_scaled)
    all_persistence.append(persistence_scaled)


# ============================================================
# COMBINE ALL LOCATIONS
# ============================================================

predictions_scaled = np.concatenate(all_predictions)
actual_scaled = np.concatenate(all_actual)
persistence_scaled = np.concatenate(all_persistence)

print("\nTotal predictions:", len(actual_scaled))


# ============================================================
# INVERSE TRANSFORM TO PHYSICAL UNITS
# ============================================================

predictions = target_scaler.inverse_transform(
    predictions_scaled
)

actual = target_scaler.inverse_transform(
    actual_scaled
)

# Important:
# Persistence values come from X_test, so they must be
# inverse-transformed using the FEATURE scaler, not the
# target scaler.

persistence = (
    persistence_scaled
    * feature_scaler.scale_[TARGET_FEATURE_INDICES]
    + feature_scaler.mean_[TARGET_FEATURE_INDICES]
)


# ============================================================
# VARIABLE-WISE EVALUATION
# ============================================================

print("\n========== VARIABLE-WISE EVALUATION ==========")

for i, target in enumerate(TARGETS):

    lstm_mae = mean_absolute_error(
        actual[:, i],
        predictions[:, i]
    )

    lstm_rmse = np.sqrt(
        mean_squared_error(
            actual[:, i],
            predictions[:, i]
        )
    )

    baseline_mae = mean_absolute_error(
        actual[:, i],
        persistence[:, i]
    )

    baseline_rmse = np.sqrt(
        mean_squared_error(
            actual[:, i],
            persistence[:, i]
        )
    )

    improvement = (
        (baseline_mae - lstm_mae) / baseline_mae
    ) * 100 if baseline_mae > 0 else float("nan")

    print(f"\n{target} ({UNITS[i]})")
    print(f"LSTM MAE:        {lstm_mae:.5f}")
    print(f"LSTM RMSE:       {lstm_rmse:.5f}")
    print(f"Persistence MAE: {baseline_mae:.5f}")
    print(f"Persistence RMSE:{baseline_rmse:.5f}")
    print(f"MAE improvement: {improvement:.2f}%")


# ============================================================
# PHYSICAL VALIDITY CHECK
# ============================================================

print("\n========== PHYSICAL VALIDITY CHECK ==========")

for i, name in enumerate(TARGETS):

    values = predictions[:, i]

    print(f"\n{name}")
    print("Minimum:", values.min())
    print("Maximum:", values.max())

    if name in [
        "wind_speed_10m",
        "wind_gusts_10m",
        "precipitation"
    ]:
        print(
            "Negative predictions:",
            (values < 0).sum()
        )

    if name == "relative_humidity_2m":
        print(
            "Below 0%:",
            (values < 0).sum()
        )

        print(
            "Above 100%:",
            (values > 100).sum()
        )


# ============================================================
# CONSTRAIN PREDICTIONS TO PHYSICAL RANGES
# ============================================================

predictions_clipped = predictions.copy()

# Wind speed cannot be negative.
predictions_clipped[:, 1] = np.maximum(
    predictions_clipped[:, 1],
    0
)

# Wind gusts cannot be negative.
predictions_clipped[:, 2] = np.maximum(
    predictions_clipped[:, 2],
    0
)

# Precipitation cannot be negative.
predictions_clipped[:, 3] = np.maximum(
    predictions_clipped[:, 3],
    0
)

# Relative humidity must be between 0 and 100.
predictions_clipped[:, 4] = np.clip(
    predictions_clipped[:, 4],
    0,
    100
)


# ============================================================
# RAW VS CONSTRAINED PREDICTION COMPARISON
# ============================================================

print("\n========== RAW vs CONSTRAINED PREDICTIONS ==========")

for i, name in enumerate(TARGETS):

    raw_mae = mean_absolute_error(
        actual[:, i],
        predictions[:, i]
    )

    clipped_mae = mean_absolute_error(
        actual[:, i],
        predictions_clipped[:, i]
    )

    raw_rmse = np.sqrt(
        mean_squared_error(
            actual[:, i],
            predictions[:, i]
        )
    )

    clipped_rmse = np.sqrt(
        mean_squared_error(
            actual[:, i],
            predictions_clipped[:, i]
        )
    )

    print(f"\n{name}")
    print(f"Raw MAE:          {raw_mae:.5f}")
    print(f"Constrained MAE:  {clipped_mae:.5f}")
    print(f"Raw RMSE:         {raw_rmse:.5f}")
    print(f"Constrained RMSE: {clipped_rmse:.5f}")


# ============================================================
# RAINFALL EVENT ANALYSIS
# ============================================================

print("\n========== RAINFALL EVENT ANALYSIS ==========")

# Target index 3 = precipitation.
actual_rain = actual[:, 3]
predicted_rain = predictions_clipped[:, 3]

# Actual rainfall event threshold.
actual_event = actual_rain >= 0.1

print(
    "Actual rainy observations:",
    actual_event.sum()
)

print(
    "Actual rainy percentage:",
    round(actual_event.mean() * 100, 2),
    "%"
)

for threshold in [0.1, 0.2, 0.5, 1.0]:

    predicted_event = predicted_rain >= threshold

    precision = precision_score(
        actual_event,
        predicted_event,
        zero_division=0
    )

    recall = recall_score(
        actual_event,
        predicted_event,
        zero_division=0
    )

    f1 = f1_score(
        actual_event,
        predicted_event,
        zero_division=0
    )

    print(f"\nPrediction threshold: {threshold} mm")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")

    print("Confusion matrix:")
    print(
        confusion_matrix(
            actual_event,
            predicted_event
        )
    )


# ============================================================
# RAINFALL EVENT: LSTM VS PERSISTENCE
# ============================================================

print(
    "\n========== RAIN EVENT: LSTM vs PERSISTENCE =========="
)

# Previous-hour rainfall in physical units.
# Target index 3 = precipitation.
rain_persistence = persistence[:, 3]

actual_event = actual[:, 3] >= 0.1

for threshold in [0.1, 0.2, 0.5, 1.0]:

    lstm_event = (
        predictions_clipped[:, 3] >= threshold
    )

    persistence_event = (
        rain_persistence >= threshold
    )

    print(f"\nThreshold: {threshold} mm")

    for model_name, predicted_event in [
        ("LSTM", lstm_event),
        ("Persistence", persistence_event)
    ]:

        precision = precision_score(
            actual_event,
            predicted_event,
            zero_division=0
        )

        recall = recall_score(
            actual_event,
            predicted_event,
            zero_division=0
        )

        f1 = f1_score(
            actual_event,
            predicted_event,
            zero_division=0
        )

        print(
            f"{model_name}: "
            f"Precision={precision:.4f}, "
            f"Recall={recall:.4f}, "
            f"F1={f1:.4f}"
        )

        print(
            "Confusion matrix:"
        )

        print(
            confusion_matrix(
                actual_event,
                predicted_event
            )
        )


print("\n========== EVALUATION COMPLETED ==========")
