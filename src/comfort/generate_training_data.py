
from pathlib import Path

import numpy as np
import pandas as pd

from comfort_scoring import calculate_comfort_score


# =====================================
# CONFIGURATION
# =====================================

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "dataset/processed/weather_features_2024.csv"

OUTPUT_DIR = ROOT / "dataset/processed"

PROFILES_FILE = OUTPUT_DIR / "synthetic_user_profiles.csv"
TRAINING_FILE = OUTPUT_DIR / "personalized_comfort_training.csv"

RANDOM_SEED = 42

NUMBER_OF_PROFILES = 100
SAMPLES_PER_MONTH = 167

rng = np.random.default_rng(RANDOM_SEED)


# =====================================
# 1. GENERATE USER PROFILES
# =====================================

def generate_profiles(number_of_profiles):

    profiles = []

    for i in range(number_of_profiles):

        profile = {
            "profile_id": f"P{i + 1:03d}",

            "preferred_temperature": round(
                rng.uniform(16, 32), 2
            ),

            "cold_sensitivity": round(
                rng.uniform(0.1, 1.0), 2
            ),

            "heat_sensitivity": round(
                rng.uniform(0.1, 1.0), 2
            ),

            "rain_sensitivity": round(
                rng.uniform(0.1, 1.0), 2
            ),

            "wind_gust_sensitivity": round(
                rng.uniform(0.1, 1.0), 2
            )
        }

        profiles.append(profile)

    return pd.DataFrame(profiles)


# =====================================
# 2. LOAD WEATHER DATA
# =====================================

print("Loading full-year weather dataset...")

df = pd.read_csv(
    INPUT_FILE,
    parse_dates=["time"]
)

print("Original records:", len(df))


# =====================================
# 3. SAMPLE WEATHER OBSERVATIONS
# =====================================

print("\nSampling weather observations by month...")

monthly_samples = []

for month in range(1, 13):

    month_data = df[df["month"] == month]

    sample_size = min(
        SAMPLES_PER_MONTH,
        len(month_data)
    )

    sample = month_data.sample(
        n=sample_size,
        random_state=RANDOM_SEED + month
    )

    monthly_samples.append(sample)

weather_sample = pd.concat(
    monthly_samples,
    ignore_index=True
)

print("Sampled weather records:", len(weather_sample))

print("\nSamples per month:")
print(weather_sample["month"].value_counts().sort_index())


# =====================================
# 4. GENERATE PROFILES
# =====================================

print("\nGenerating user profiles...")

profiles = generate_profiles(NUMBER_OF_PROFILES)

profiles.to_csv(
    PROFILES_FILE,
    index=False
)

print("Generated profiles:", len(profiles))
print("Saved profiles to:", PROFILES_FILE)


# =====================================
# 5. GENERATE PERSONALIZED LABELS
# =====================================

print("\nGenerating personalized comfort labels...")

training_parts = []

for index, profile in profiles.iterrows():

    profile_id = profile["profile_id"]

    preferences = {
        "preferred_temperature": profile["preferred_temperature"],
        "cold_sensitivity": profile["cold_sensitivity"],
        "heat_sensitivity": profile["heat_sensitivity"],
        "rain_sensitivity": profile["rain_sensitivity"],
        "wind_gust_sensitivity": profile["wind_gust_sensitivity"]
    }

    results = calculate_comfort_score(
        weather_sample,
        preferences
    )

    # Add profile information
    results["profile_id"] = profile_id

    for key, value in preferences.items():
        results[key] = value

    training_parts.append(results)

    if (index + 1) % 10 == 0:
        print(
            f"Processed {index + 1}/{NUMBER_OF_PROFILES} profiles"
        )


# =====================================
# 6. COMBINE TRAINING DATA
# =====================================

training_data = pd.concat(
    training_parts,
    ignore_index=True
)

# Reorder important columns
first_columns = [
    "profile_id",
    "point_id",
    "time",
    "month",
    "apparent_temperature",
    "precipitation",
    "wind_gusts_10m",
    "preferred_temperature",
    "cold_sensitivity",
    "heat_sensitivity",
    "rain_sensitivity",
    "wind_gust_sensitivity",
    "thermal_score",
    "rain_score",
    "wind_gust_score",
    "comfort_score"
]

remaining_columns = [
    col for col in training_data.columns
    if col not in first_columns
]

training_data = training_data[
    first_columns + remaining_columns
]


# =====================================
# 7. SAVE TRAINING DATA
# =====================================

training_data.to_csv(
    TRAINING_FILE,
    index=False
)


# =====================================
# 8. SUMMARY
# =====================================

print("\n========== TRAINING DATA SUMMARY ==========")

print("Number of profiles:", profiles.shape[0])
print("Weather observations:", weather_sample.shape[0])
print("Training records:", training_data.shape[0])

print(
    "Unique weather observations:",
    training_data[["point_id", "time"]].drop_duplicates().shape[0]
)

print(
    "Unique profile-weather combinations:",
    training_data[["profile_id", "point_id", "time"]]
    .drop_duplicates().shape[0]
)

print("\nComfort score statistics:")
print(training_data["comfort_score"].describe().round(2))

print("\nMissing values:", training_data.isnull().sum().sum())

print("\nSaved training dataset to:", TRAINING_FILE)
