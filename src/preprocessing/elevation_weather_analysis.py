
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "dataset/processed/weather_features_2024.csv"
OUTPUT_DIR = ROOT / "reports/elevation_analysis"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT_FILE)

# One annual average per geographical point
location_stats = (
    df.groupby("point_id")
    .agg(
        temperature=("temperature_2m", "mean"),
        apparent_temperature=("apparent_temperature", "mean"),
        wind_speed=("wind_speed_10m", "mean"),
        humidity=("relative_humidity_2m", "mean"),
        elevation=("elevation", "first"),
        latitude=("requested_latitude", "first"),
        longitude=("requested_longitude", "first")
    )
    .reset_index()
)

print("\nELEVATION STATISTICS")
print(location_stats["elevation"].describe())

print("\nCORRELATIONS")
print(
    location_stats[
        ["elevation", "temperature", "apparent_temperature", "wind_speed"]
    ].corr().round(3)
)

# Elevation vs temperature
plt.figure(figsize=(10, 6))

plt.scatter(
    location_stats["elevation"],
    location_stats["temperature"],
    alpha=0.7
)

plt.xlabel("Elevation (m)")
plt.ylabel("Annual Average Temperature (°C)")
plt.title("Elevation vs Annual Average Temperature")
plt.grid(True)

plt.savefig(
    OUTPUT_DIR / "elevation_vs_temperature.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# Elevation vs apparent temperature
plt.figure(figsize=(10, 6))

plt.scatter(
    location_stats["elevation"],
    location_stats["apparent_temperature"],
    alpha=0.7
)

plt.xlabel("Elevation (m)")
plt.ylabel("Annual Average Apparent Temperature (°C)")
plt.title("Elevation vs Annual Average Apparent Temperature")
plt.grid(True)

plt.savefig(
    OUTPUT_DIR / "elevation_vs_apparent_temperature.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

location_stats.to_csv(
    OUTPUT_DIR / "location_weather_statistics.csv",
    index=False
)

print("\nElevation analysis completed!")
print("Saved to:", OUTPUT_DIR)
