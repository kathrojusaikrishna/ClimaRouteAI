
import osmnx as ox
import pandas as pd
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

GRAPH_FILE = (
    PROJECT_ROOT
    / "dataset/processed/warangal_driving_weather_graph.graphml"
)

print("Loading graph...")
G = ox.load_graphml(GRAPH_FILE)

records = []

for u, v, key, data in G.edges(keys=True, data=True):

    records.append({
        "source": u,
        "target": v,
        "comfort": float(data["comfort_score"]),
        "weather_cost": float(data["weather_cost"]),
        "travel_time": float(data["travel_time_minutes"]),
        "apparent_temperature": float(data["apparent_temperature"]),
        "wind_speed": float(data["wind_speed_10m"]),
        "wind_gusts": float(data["wind_gusts_10m"]),
        "rain_probability": float(data["rain_probability"])
    })

df = pd.DataFrame(records)

print("\n========== COMFORT DISTRIBUTION ==========")

print(df["comfort"].describe())

print("\nUnique comfort values:",
      df["comfort"].round(3).nunique())

print("\nComfort score frequencies:")
print(
    df["comfort"].round(2)
    .value_counts()
    .head(15)
)

print("\n========== WEATHER VARIATION ==========")

for column in [
    "apparent_temperature",
    "wind_speed",
    "wind_gusts",
    "rain_probability"
]:

    print(f"\n{column}")
    print(df[column].describe())

print("\n========== COMFORT RANGES ==========")

bins = [0, 90, 91, 92, 93, 94, 95, 96, 97, 100]

df["comfort_range"] = pd.cut(
    df["comfort"],
    bins=bins,
    include_lowest=True
)

print(
    df["comfort_range"]
    .value_counts()
    .sort_index()
)

print("\n========== WEATHER COST ==========")

print("Total edges:", len(df))
print("Unique weather costs:", df["weather_cost"].round(5).nunique())
print("Minimum weather cost:", df["weather_cost"].min())
print("Maximum weather cost:", df["weather_cost"].max())

print("\nAnalysis completed.")
