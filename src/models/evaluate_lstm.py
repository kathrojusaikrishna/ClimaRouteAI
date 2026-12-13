
import numpy as np
import tensorflow as tf
import joblib

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

DATA_DIR = "dataset/processed/lstm"

SEQUENCE_LENGTH = 24
BATCH_SIZE = 256

# Load test data
X_test = np.load(f"{DATA_DIR}/test_X.npy")
y_test = np.load(f"{DATA_DIR}/test_y.npy")

# Load model and scaler
model = tf.keras.models.load_model(
    "models/lstm_weather_best.keras"
)

target_scaler = joblib.load(
    "models/lstm_target_scaler.pkl"
)

all_predictions = []
all_actual = []
all_persistence = []

# Evaluate each geographical location independently
for i in range(X_test.shape[0]):

    # Exactly 1440 valid windows per location
    dummy_targets = np.zeros(
        len(X_test[i]) - SEQUENCE_LENGTH,
        dtype=np.float32
    )

    location_dataset = (
        tf.keras.utils.timeseries_dataset_from_array(
            data=X_test[i],
            targets=dummy_targets,
            sequence_length=SEQUENCE_LENGTH,
            sequence_stride=1,
            shuffle=False,
            batch_size=BATCH_SIZE
        )
    )

    # Remove dummy targets
    location_dataset = location_dataset.map(
        lambda x, y: x
    )

    # Predict only for this location
    location_predictions = model.predict(
        location_dataset,
        verbose=0
    )

    # Actual next-hour apparent temperatures
    location_actual = y_test[
        i, SEQUENCE_LENGTH:, :
    ]

    # Persistence: use the last observed apparent temperature
    location_persistence = X_test[
        i, SEQUENCE_LENGTH - 1:-1, 1
    ].reshape(-1, 1)

    # Verify individual location counts
    assert len(location_predictions) == 1440
    assert len(location_actual) == 1440
    assert len(location_persistence) == 1440

    all_predictions.append(location_predictions)
    all_actual.append(location_actual)
    all_persistence.append(location_persistence)

# Combine all locations
predictions_scaled = np.concatenate(all_predictions)
actual_scaled = np.concatenate(all_actual)
persistence_scaled = np.concatenate(all_persistence)

print("LSTM predictions:", predictions_scaled.shape)
print("Actual values:", actual_scaled.shape)
print("Persistence predictions:", persistence_scaled.shape)

# Convert normalized values back to Celsius
predictions = target_scaler.inverse_transform(
    predictions_scaled
)

actual = target_scaler.inverse_transform(
    actual_scaled
)

persistence = target_scaler.inverse_transform(
    persistence_scaled
)

# Evaluation function
def evaluate(name, y_true, y_pred):

    mae = mean_absolute_error(y_true, y_pred)

    rmse = np.sqrt(
        mean_squared_error(y_true, y_pred)
    )

    r2 = r2_score(y_true, y_pred)

    print(f"\n{name}")
    print(f"MAE:  {mae:.4f} °C")
    print(f"RMSE: {rmse:.4f} °C")
    print(f"R2:   {r2:.4f}")

    return mae, rmse, r2


# Final evaluation
assert len(actual) == len(predictions) == len(persistence)

lstm_metrics = evaluate(
    "LSTM",
    actual,
    predictions
)

baseline_metrics = evaluate(
    "Persistence Baseline",
    actual,
    persistence
)

improvement = (
    (baseline_metrics[0] - lstm_metrics[0])
    / baseline_metrics[0]
) * 100

print("\nLSTM improvement over persistence:")
print(f"MAE improvement: {improvement:.2f}%")
