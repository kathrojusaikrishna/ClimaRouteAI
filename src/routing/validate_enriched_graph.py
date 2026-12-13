
import osmnx as ox
import pandas as pd
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

GRAPH_FILE = (
    PROJECT_ROOT / "dataset/processed"
    / "warangal_weather_road_network.graphml"
)

print("Loading enriched road network...")
G = ox.load_graphml(GRAPH_FILE)

print("\n========== GRAPH SUMMARY ==========")
print("Nodes:", G.number_of_nodes())
print("Edges:", G.number_of_edges())

required_attributes = [
    "comfort_score",
    "apparent_temperature",
    "wind_speed_10m",
    "wind_gusts_10m",
    "relative_humidity_2m",
    "precipitation",
    "rain_probability",
    "estimated_speed_kmh",
    "travel_time_minutes",
    "weather_cost"
]

edge_records = []

missing_attributes = {
    attr: 0 for attr in required_attributes
}

for u, v, key, data in G.edges(keys=True, data=True):
    record = {}

    for attr in required_attributes:
        if attr not in data:
            missing_attributes[attr] += 1
        else:
            record[attr] = float(data[attr])

    record["highway"] = str(data.get("highway", "unknown"))
    edge_records.append(record)

df = pd.DataFrame(edge_records)

print("\n========== MISSING ATTRIBUTES ==========")
for attr, count in missing_attributes.items():
    print(f"{attr}: {count}")

print("\n========== NUMERICAL VALIDATION ==========")

for col in required_attributes:
    if col in df.columns:
        print(
            f"{col}: "
            f"min={df[col].min():.4f}, "
            f"max={df[col].max():.4f}, "
            f"missing={df[col].isna().sum()}"
        )

print("\n========== ROAD TYPE DISTRIBUTION ==========")
print(df["highway"].value_counts().head(20))

print("\n========== INVALID VALUES ==========")

checks = {
    "Invalid comfort scores": (
        (df["comfort_score"] < 0) |
        (df["comfort_score"] > 100)
    ).sum(),

    "Non-positive speeds": (
        df["estimated_speed_kmh"] <= 0
    ).sum(),

    "Negative travel times": (
        df["travel_time_minutes"] < 0
    ).sum(),

    "Negative weather costs": (
        df["weather_cost"] < 0
    ).sum(),

    "Non-finite values": (
        ~np.isfinite(
            df[required_attributes].to_numpy()
        )
    ).sum()
}

for label, count in checks.items():
    print(f"{label}: {count}")

print("\nValidation completed.")
