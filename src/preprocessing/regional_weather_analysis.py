
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "dataset/processed/weather_features_2024.csv"
OUTPUT_DIR = ROOT / "reports/regional_analysis"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# =====================================
# 1. LOAD DATA
# =====================================

df = pd.read_csv(INPUT_FILE)

# =====================================
# 2. CLASSIFY GEOGRAPHICAL REGIONS
# =====================================

locations = df[
    ["point_id", "requested_latitude", "requested_longitude"]
].drop_duplicates("point_id").copy()


def classify_region(row):

    lat = row["requested_latitude"]
    lon = row["requested_longitude"]

    if lat >= 27:
        return "North"

    elif lat < 15:
        return "South"

    elif lon < 75:
        return "West"

    elif lon >= 85:
        return "East"

    else:
        return "Central"


locations["region"] = locations.apply(
    classify_region,
    axis=1
)

df = df.merge(
    locations[["point_id", "region"]],
    on="point_id",
    how="left"
)

print("\nLOCATIONS PER REGION")
print(locations["region"].value_counts())

# =====================================
# 3. ANNUAL REGIONAL STATISTICS
# =====================================

weather_columns = [
    "temperature_2m",
    "apparent_temperature",
    "relative_humidity_2m",
    "wind_speed_10m",
    "wind_gusts_10m",
    "precipitation",
    "cloud_cover",
    "shortwave_radiation"
]

regional_stats = df.groupby("region")[weather_columns].mean().round(2)

print("\nANNUAL REGIONAL WEATHER STATISTICS")
print(regional_stats)

regional_stats.to_csv(
    OUTPUT_DIR / "annual_regional_statistics.csv"
)

# =====================================
# 4. MONTHLY REGIONAL STATISTICS
# =====================================

monthly_regional = (
    df.groupby(["region", "month"])[weather_columns]
    .mean()
    .round(2)
    .reset_index()
)

monthly_regional.to_csv(
    OUTPUT_DIR / "monthly_regional_statistics.csv",
    index=False
)

print("\nMONTHLY REGIONAL STATISTICS")
print(monthly_regional.head(20))

# =====================================
# 5. REGIONAL TEMPERATURE COMPARISON
# =====================================

temperature_pivot = monthly_regional.pivot(
    index="month",
    columns="region",
    values="temperature_2m"
)

temperature_pivot.plot(
    figsize=(12, 6),
    marker="o"
)

plt.title("Monthly Temperature by Region - India (2024)")
plt.xlabel("Month")
plt.ylabel("Temperature (°C)")
plt.xticks(range(1, 13))
plt.grid(True)
plt.legend(title="Region")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "regional_temperature.png",
    dpi=300
)

plt.show()

# =====================================
# 6. REGIONAL APPARENT TEMPERATURE
# =====================================

apparent_pivot = monthly_regional.pivot(
    index="month",
    columns="region",
    values="apparent_temperature"
)

apparent_pivot.plot(
    figsize=(12, 6),
    marker="o"
)

plt.title("Monthly Apparent Temperature by Region - India (2024)")
plt.xlabel("Month")
plt.ylabel("Apparent Temperature (°C)")
plt.xticks(range(1, 13))
plt.grid(True)
plt.legend(title="Region")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "regional_apparent_temperature.png",
    dpi=300
)

plt.show()

# =====================================
# 7. REGIONAL HUMIDITY
# =====================================

humidity_pivot = monthly_regional.pivot(
    index="month",
    columns="region",
    values="relative_humidity_2m"
)

humidity_pivot.plot(
    figsize=(12, 6),
    marker="o"
)

plt.title("Monthly Humidity by Region - India (2024)")
plt.xlabel("Month")
plt.ylabel("Relative Humidity (%)")
plt.xticks(range(1, 13))
plt.grid(True)
plt.legend(title="Region")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "regional_humidity.png",
    dpi=300
)

plt.show()

print("\nRegional analysis completed!")
print("Reports saved to:", OUTPUT_DIR)
