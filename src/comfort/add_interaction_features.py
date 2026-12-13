
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "dataset/processed/ml"

FEATURES = [
    "temperature_difference",
    "cold_effect",
    "heat_effect"
]

for filename in ["train.csv", "test.csv"]:

    path = DATA_DIR / filename
    df = pd.read_csv(path)

    # Positive: warmer than preferred
    # Negative: colder than preferred
    df["temperature_difference"] = (
        df["apparent_temperature"]
        - df["preferred_temperature"]
    )

    # Cold discomfort contribution
    df["cold_effect"] = (
        df["cold_sensitivity"]
        * (-df["temperature_difference"]).clip(lower=0)
    )

    # Heat discomfort contribution
    df["heat_effect"] = (
        df["heat_sensitivity"]
        * df["temperature_difference"].clip(lower=0)
    )

    df.to_csv(path, index=False)

    print(f"Updated {filename}")
    print("Shape:", df.shape)

print("\nInteraction features created!")
