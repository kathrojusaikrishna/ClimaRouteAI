
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

TRAIN = ROOT / "dataset/processed/ml/train.csv"
TEST = ROOT / "dataset/processed/ml/test.csv"
ERRORS = ROOT / "reports/xgboost_evaluation/worst_predictions.csv"

train = pd.read_csv(TRAIN)
test = pd.read_csv(TEST)
errors = pd.read_csv(ERRORS)

# Profile-level statistics
profiles = test.groupby("profile_id").agg(
    preferred_temperature=("preferred_temperature", "first"),
    heat_sensitivity=("heat_sensitivity", "first"),
    cold_sensitivity=("cold_sensitivity", "first"),
    test_records=("comfort_score", "count")
)

print("\nTEST PROFILE DISTRIBUTION")
print(profiles.describe().round(3))

# High-sensitivity profile analysis
high_sensitivity = profiles[
    (profiles["heat_sensitivity"] >= 0.7) &
    (profiles["cold_sensitivity"] >= 0.7)
]

print("\nPROFILES WITH HIGH HEAT AND COLD SENSITIVITY")
print(high_sensitivity)

# Error concentration
print("\nWORST-ERROR PROFILE FREQUENCY")
print(errors["profile_id"].value_counts().head(10))

# Compare training and test profile ranges
print("\nTRAINING PROFILE RANGES")
print(
    train.groupby("profile_id")[
        ["preferred_temperature", "heat_sensitivity",
         "cold_sensitivity"]
    ].first().describe().round(3)
)

print("\nTEST PROFILE RANGES")
print(profiles[
    ["preferred_temperature", "heat_sensitivity",
     "cold_sensitivity"]
].describe().round(3))
