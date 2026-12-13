
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "dataset/processed/personalized_comfort_training.csv"
OUTPUT_DIR = ROOT / "dataset/processed/ml"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT_FILE)

# Input features
FEATURES = [
    "apparent_temperature",
    "precipitation",
    "wind_gusts_10m",
    "preferred_temperature",
    "cold_sensitivity",
    "heat_sensitivity",
    "rain_sensitivity",
    "wind_gust_sensitivity"
]

TARGET = "comfort_score"

X = df[FEATURES]
y = df[TARGET]
groups = df["profile_id"]

# Split by user profile, not by individual rows
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups=groups)
)

train_df = df.iloc[train_idx].copy()
test_df = df.iloc[test_idx].copy()

# Save only selected features, target and profile ID
train_output = train_df[["profile_id"] + FEATURES + [TARGET]]
test_output = test_df[["profile_id"] + FEATURES + [TARGET]]

train_output.to_csv(OUTPUT_DIR / "train.csv", index=False)
test_output.to_csv(OUTPUT_DIR / "test.csv", index=False)

train_profiles = set(train_df["profile_id"])
test_profiles = set(test_df["profile_id"])

print("\nDATASET PREPARATION RESULTS")
print("-" * 40)

print("Original records:", len(df))
print("Training records:", len(train_df))
print("Testing records:", len(test_df))

print("\nTraining profiles:", len(train_profiles))
print("Testing profiles:", len(test_profiles))

print("Overlapping profiles:", len(train_profiles & test_profiles))

print("\nTraining shape:", train_output.shape)
print("Testing shape:", test_output.shape)

print("\nSaved files:")
print("dataset/processed/ml/train.csv")
print("dataset/processed/ml/test.csv")
