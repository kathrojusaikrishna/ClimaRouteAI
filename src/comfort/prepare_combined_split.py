
from pathlib import Path
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[2]

INPUT = ROOT / "dataset/processed/personalized_comfort_training.csv"
OUTPUT = ROOT / "dataset/processed/combined_split"

OUTPUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT)

# First split: separate user profiles
profile_split = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, test_idx = next(
    profile_split.split(df, groups=df["profile_id"])
)

train_profiles_df = df.iloc[train_idx].copy()
test_profiles_df = df.iloc[test_idx].copy()

# Separate weather observations within each profile group
def split_weather(data):
    weather_groups = (
        data["point_id"].astype(str)
        + "_"
        + data["time"].astype(str)
    )

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42
    )

    train_i, test_i = next(
        splitter.split(data, groups=weather_groups)
    )

    return data.iloc[train_i], data.iloc[test_i]


train_df, _ = split_weather(train_profiles_df)
_, test_df = split_weather(test_profiles_df)

train_df.to_csv(OUTPUT / "train.csv", index=False)
test_df.to_csv(OUTPUT / "test.csv", index=False)

train_profile_ids = set(train_df["profile_id"])
test_profile_ids = set(test_df["profile_id"])

train_weather = set(
    zip(train_df["point_id"], train_df["time"])
)

test_weather = set(
    zip(test_df["point_id"], test_df["time"])
)

print("\nCOMBINED GENERALIZATION SPLIT")
print("-" * 45)

print("Training records:", len(train_df))
print("Testing records:", len(test_df))

print("Training profiles:", len(train_profile_ids))
print("Testing profiles:", len(test_profile_ids))

print("Profile overlap:", len(train_profile_ids & test_profile_ids))
print("Weather overlap:", len(train_weather & test_weather))

print("\nSaved datasets to:", OUTPUT)
