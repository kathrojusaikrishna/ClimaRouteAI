
import pandas as pd
import osmnx as ox
import numpy as np

from pathlib import Path
from scipy.spatial import cKDTree

PROJECT_ROOT = Path(__file__).resolve().parents[2]

GRAPH_FILE = (
    PROJECT_ROOT / "dataset" / "processed"
    / "warangal_largest_component.graphml"
)

WEATHER_FILE = (
    PROJECT_ROOT / "dataset" / "live"
    / "warangal_unique_weather_cells.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT / "dataset" / "processed"
    / "warangal_node_weather_mapping.csv"
)

print("Loading road network...")
G = ox.load_graphml(GRAPH_FILE)

print("Loading weather cells...")
weather = pd.read_csv(WEATHER_FILE)

node_data = pd.DataFrame([
    {"node_id": node, "latitude": data["y"], "longitude": data["x"]}
    for node, data in G.nodes(data=True)
])

# Approximate local distance conversion for Warangal.
latitude_factor = 111.32
longitude_factor = 111.32 * np.cos(np.radians(17.85))

weather_coords = np.column_stack([
    weather["returned_latitude"] * latitude_factor,
    weather["returned_longitude"] * longitude_factor
])

node_coords = np.column_stack([
    node_data["latitude"] * latitude_factor,
    node_data["longitude"] * longitude_factor
])

tree = cKDTree(weather_coords)

distances, indices = tree.query(node_coords, k=1)

node_data["weather_cell_id"] = (
    weather.iloc[indices]["weather_cell_id"].to_numpy()
)

node_data["weather_distance_km"] = distances

node_data.to_csv(OUTPUT_FILE, index=False)

print("\n========== MAPPING SUMMARY ==========")
print("Road nodes:", len(node_data))
print("Weather cells:", len(weather))
print("Mapped nodes:", node_data["weather_cell_id"].notna().sum())

print(
    "Average distance (km):",
    round(node_data["weather_distance_km"].mean(), 3)
)

print(
    "Median distance (km):",
    round(node_data["weather_distance_km"].median(), 3)
)

print(
    "Maximum distance (km):",
    round(node_data["weather_distance_km"].max(), 3)
)

print("\nDistance coverage:")
for threshold in [2, 5, 10]:
    percentage = (
        node_data["weather_distance_km"].le(threshold).mean() * 100
    )
    print(f"Within {threshold} km: {percentage:.2f}%")

print("\nSaved:", OUTPUT_FILE)
