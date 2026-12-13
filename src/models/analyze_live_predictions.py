
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT
    / "dataset/live/india_weather_predictions.csv"
)

df = pd.read_csv(DATA_PATH)

print("\n========== PREDICTION ANALYSIS ==========")

print("\n1. Dataset information")
print("Shape:", df.shape)
print("Unique locations:", df["point_id"].nunique())
print("Duplicate locations:", df["point_id"].duplicated().sum())

print("\n2. Comfort score statistics")
print(df["comfort_score"].describe())

print("\n3. Comfort score distribution")

bins = [0, 40, 60, 80, 90, 100]
labels = [
    "0-40",
    "40-60",
    "60-80",
    "80-90",
    "90-100"
]

df["comfort_category"] = pd.cut(
    df["comfort_score"],
    bins=bins,
    labels=labels,
    include_lowest=True
)

print(df["comfort_category"].value_counts().sort_index())

print("\n4. Weather prediction statistics")

weather_columns = [
    "apparent_temperature",
    "wind_speed_10m",
    "wind_gusts_10m",
    "relative_humidity_2m",
    "precipitation",
    "rain_probability",
]

print(df[weather_columns].describe().round(2))

print("\n5. Highest comfort locations")

print(
    df.nlargest(10, "comfort_score")[
        ["point_id", "latitude", "longitude", "comfort_score"]
    ].to_string(index=False)
)

print("\n6. Lowest comfort locations")

print(
    df.nsmallest(10, "comfort_score")[
        ["point_id", "latitude", "longitude", "comfort_score"]
    ].to_string(index=False)
)

print("\n7. Rain predictions")
print(df["rain_predicted"].value_counts())

print("\n8. Forecast timestamps")
print(df["forecast_time"].value_counts())

print("\n========== ANALYSIS COMPLETED ==========")
