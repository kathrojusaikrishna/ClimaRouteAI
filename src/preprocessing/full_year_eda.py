
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "dataset/processed/weather_features_2024.csv"
OUTPUT_DIR = ROOT / "reports/eda"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT_FILE)

df["time"] = pd.to_datetime(df["time"], utc=True)

# =====================================
# 1. MONTHLY WEATHER STATISTICS
# =====================================

monthly = df.groupby("month").agg({
    "temperature_2m": "mean",
    "apparent_temperature": "mean",
    "relative_humidity_2m": "mean",
    "wind_speed_10m": "mean",
    "precipitation": "mean",
    "cloud_cover": "mean",
    "shortwave_radiation": "mean"
}).round(2)

print("\nMONTHLY WEATHER STATISTICS")
print(monthly)

monthly.to_csv(OUTPUT_DIR / "monthly_weather_statistics.csv")


# =====================================
# 2. MONTHLY TEMPERATURE PATTERN
# =====================================

plt.figure(figsize=(10, 5))

plt.plot(
    monthly.index,
    monthly["temperature_2m"],
    marker="o",
    label="Temperature"
)

plt.plot(
    monthly.index,
    monthly["apparent_temperature"],
    marker="o",
    label="Apparent Temperature"
)

plt.xlabel("Month")
plt.ylabel("Temperature (°C)")
plt.title("Monthly Temperature Patterns - India (2024)")
plt.xticks(range(1, 13))
plt.legend()
plt.grid(True)

plt.savefig(
    OUTPUT_DIR / "monthly_temperature.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# =====================================
# 3. MONTHLY WIND SPEED
# =====================================

plt.figure(figsize=(10, 5))

plt.plot(
    monthly.index,
    monthly["wind_speed_10m"],
    marker="o"
)

plt.xlabel("Month")
plt.ylabel("Wind Speed (km/h)")
plt.title("Monthly Average Wind Speed - India (2024)")
plt.xticks(range(1, 13))
plt.grid(True)

plt.savefig(
    OUTPUT_DIR / "monthly_wind_speed.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# =====================================
# 4. MONTHLY HUMIDITY
# =====================================

plt.figure(figsize=(10, 5))

plt.plot(
    monthly.index,
    monthly["relative_humidity_2m"],
    marker="o"
)

plt.xlabel("Month")
plt.ylabel("Relative Humidity (%)")
plt.title("Monthly Average Humidity - India (2024)")
plt.xticks(range(1, 13))
plt.grid(True)

plt.savefig(
    OUTPUT_DIR / "monthly_humidity.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# =====================================
# 5. MONTHLY PRECIPITATION
# =====================================

plt.figure(figsize=(10, 5))

plt.plot(
    monthly.index,
    monthly["precipitation"],
    marker="o"
)

plt.xlabel("Month")
plt.ylabel("Average Hourly Precipitation (mm)")
plt.title("Monthly Average Precipitation - India (2024)")
plt.xticks(range(1, 13))
plt.grid(True)

plt.savefig(
    OUTPUT_DIR / "monthly_precipitation.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


print("\nEDA completed!")
print("Reports saved to:", OUTPUT_DIR)
