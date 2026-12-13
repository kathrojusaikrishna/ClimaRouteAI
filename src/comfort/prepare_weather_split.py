
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[2]

INPUT = ROOT / "dataset/processed/personalized_comfort_training.csv"
OUTPUT = ROOT / "dataset/processed/weather_split"

OUTPUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT)

# Each unique point and timestamp is one weather observation
weather_groups = (
    df["point_id"].astype(str) + "_" + df["time"].astype(str)
)

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(df, groups=weather_groups)
)

train_df = df.iloc[train_idx].copy()
test_df = df.iloc[test_idx].copy()

train_df.to_csv(OUTPUT / "train.csv", index=False)
test_df.to_csv(OUTPUT / "test.csv", index=False)

train_weather = set(weather_groups.iloc[train_idx])
test_weather = set(weather_groups.iloc[test_idx])

print("\nWEATHER-WISE SPLIT")
print("-" * 40)

print("Training records:", len(train_df))
print("Testing records:", len(test_df))

print("Training weather observations:", len(train_weather))
print("Testing weather observations:", len(test_weather))

print(
    "Overlapping weather observations:",
    len(train_weather & test_weather)
)

print("\nTraining profiles:", train_df["profile_id"].nunique())
print("Testing profiles:", test_df["profile_id"].nunique())

print("\nSaved datasets to:", OUTPUT)
