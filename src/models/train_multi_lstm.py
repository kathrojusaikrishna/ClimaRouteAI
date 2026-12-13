
import os
import numpy as np
import tensorflow as tf

from tensorflow.keras import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint
)

DATA_DIR = "dataset/processed/lstm"
MODEL_DIR = "models"

SEQUENCE_LENGTH = 24
BATCH_SIZE = 256
EPOCHS = 10

os.makedirs(MODEL_DIR, exist_ok=True)

# Load normalized input features
X_train = np.load(f"{DATA_DIR}/train_X.npy")
X_val = np.load(f"{DATA_DIR}/validation_X.npy")

# Load five normalized targets
y_train = np.load(f"{DATA_DIR}/train_y_multi.npy")
y_val = np.load(f"{DATA_DIR}/validation_y_multi.npy")


def create_dataset(X, y, shuffle=False):

    datasets = []

    for i in range(X.shape[0]):

        ds = tf.keras.utils.timeseries_dataset_from_array(
            data=X[i],
            targets=y[i, SEQUENCE_LENGTH:],
            sequence_length=SEQUENCE_LENGTH,
            sequence_stride=1,
            shuffle=False,
            batch_size=BATCH_SIZE
        )

        datasets.append(ds)

    dataset = datasets[0]

    for ds in datasets[1:]:
        dataset = dataset.concatenate(ds)

    if shuffle:
        dataset = dataset.shuffle(
            buffer_size=10000,
            reshuffle_each_iteration=True
        )

    return dataset.prefetch(tf.data.AUTOTUNE)


train_dataset = create_dataset(
    X_train, y_train, shuffle=True
)

val_dataset = create_dataset(X_val, y_val)


# Build multi-output LSTM
model = Sequential([
    Input(shape=(SEQUENCE_LENGTH, 8)),

    LSTM(64),

    Dropout(0.2),

    Dense(32, activation="relu"),

    Dense(5)
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="mse",
    metrics=["mae"]
)

model.summary()


callbacks = [
    EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True
    ),

    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=0.00001
    ),

    ModelCheckpoint(
        filepath=f"{MODEL_DIR}/lstm_multi_best.keras",
        monitor="val_loss",
        save_best_only=True
    )
]


history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=EPOCHS,
    callbacks=callbacks
)

model.save(f"{MODEL_DIR}/lstm_multi_final.keras")

print("\nMulti-output LSTM training completed.")
print("Best model: models/lstm_multi_best.keras")
print("Final model: models/lstm_multi_final.keras")
