
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "dataset/processed/personalized_comfort_training.csv"
OUTPUT_DIR = ROOT / "reports/comfort_analysis"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT_FILE)

# =====================================
# 1. SCORE DISTRIBUTION
# =====================================

print("\nCOMFORT SCORE STATISTICS")
print(df["comfort_score"].describe())

plt.figure(figsize=(10, 5))
plt.hist(df["comfort_score"], bins=40)

plt.xlabel("Comfort Score")
plt.ylabel("Frequency")
plt.title("Personalized Comfort Score Distribution")

plt.savefig(
    OUTPUT_DIR / "comfort_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# =====================================
# 2. PERSONALIZATION CHECK
# =====================================

weather_key = ["point_id", "time"]

profile_variation = (
    df.groupby(weather_key)["comfort_score"]
    .agg(["min", "max", "std"])
)

print("\nPERSONALIZATION CHECK")
print(profile_variation.describe())

print(
    "Weather observations with identical scores "
    "across all profiles:",
    (profile_variation["std"] < 1e-9).sum()
)


# =====================================
# 3. PROFILE-LEVEL SCORES
# =====================================

profile_stats = (
    df.groupby("profile_id")["comfort_score"]
    .agg(["mean", "std", "min", "max"])
)

print("\nPROFILE-LEVEL COMFORT STATISTICS")
print(profile_stats.head(10))

profile_stats.to_csv(
    OUTPUT_DIR / "profile_comfort_statistics.csv"
)


# =====================================
# 4. FEATURE CORRELATION
# =====================================

columns = [
    "apparent_temperature",
    "precipitation",
    "wind_gusts_10m",
    "preferred_temperature",
    "cold_sensitivity",
    "heat_sensitivity",
    "rain_sensitivity",
    "wind_gust_sensitivity",
    "comfort_score"
]

correlation = df[columns].corr()

print("\nCORRELATION WITH COMFORT SCORE")
print(
    correlation["comfort_score"]
    .sort_values(ascending=False)
)

correlation.to_csv(
    OUTPUT_DIR / "comfort_correlations.csv"
)


# =====================================
# 5. PROFILE COMPARISON
# =====================================

plt.figure(figsize=(12, 5))

plt.hist(
    profile_stats["mean"],
    bins=25
)

plt.xlabel("Average Comfort Score per Profile")
plt.ylabel("Number of Profiles")
plt.title("Distribution of Average Comfort Across Profiles")

plt.savefig(
    OUTPUT_DIR / "profile_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nAnalysis completed!")
print("Reports saved to:", OUTPUT_DIR)
