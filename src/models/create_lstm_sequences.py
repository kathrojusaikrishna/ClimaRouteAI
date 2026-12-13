
import numpy as np
import tensorflow as tf

DATA_DIR = "dataset/processed/lstm"

SEQUENCE_LENGTH = 24
BATCH_SIZE = 256

# Load normalized arrays
X_train = np.load(f"{DATA_DIR}/train_X.npy")
y_train = np.load(f"{DATA_DIR}/train_y.npy")

X_val = np.load(f"{DATA_DIR}/validation_X.npy")
y_val = np.load(f"{DATA_DIR}/validation_y.npy")

X_test = np.load(f"{DATA_DIR}/test_X.npy")
y_test = np.load(f"{DATA_DIR}/test_y.npy")


def create_dataset(X, y, shuffle=False):

    datasets = []

    # Process each geographical location independently
    for i in range(X.shape[0]):

        location_dataset = (
            tf.keras.utils.timeseries_dataset_from_array(
                data=X[i],
                targets=y[i, SEQUENCE_LENGTH:],
                sequence_length=SEQUENCE_LENGTH,
                sequence_stride=1,
                shuffle=False,
                batch_size=BATCH_SIZE
            )
        )

        datasets.append(location_dataset)

    # Combine all location datasets
    dataset = datasets[0]

    for location_dataset in datasets[1:]:
        dataset = dataset.concatenate(location_dataset)

    if shuffle:
        dataset = dataset.shuffle(
            buffer_size=10000,
            reshuffle_each_iteration=True
        )

    return dataset.prefetch(tf.data.AUTOTUNE)


# Create datasets
train_dataset = create_dataset(X_train, y_train, shuffle=True)

val_dataset = create_dataset(X_val, y_val)

test_dataset = create_dataset(X_test, y_test)


# Inspect one batch
for X_batch, y_batch in train_dataset.take(1):

    print("Input batch shape:", X_batch.shape)
    print("Target batch shape:", y_batch.shape)


print("\nExpected shapes:")
print("Input: (batch_size, 24, 8)")
print("Target: (batch_size, 1)")

print("\nTotal training windows:", X_train.shape[0] * (X_train.shape[1] - SEQUENCE_LENGTH))
print("Total validation windows:", X_val.shape[0] * (X_val.shape[1] - SEQUENCE_LENGTH))
print("Total testing windows:", X_test.shape[0] * (X_test.shape[1] - SEQUENCE_LENGTH))
