
import pandas as pd
import numpy as np
from pathlib import Path
from scipy.spatial import cKDTree

PROJECT_ROOT = Path(__file__).resolve().parents[2]

weather_path = (
    PROJECT_ROOT / "dataset" / "live" /
    "india_weather_predictions.csv"
)

weather = pd.read_csv(weather_path)

# Warangal road-network bounds
import osmnx as ox

graph_path = (
    PROJECT_ROOT / "dataset" / "processed" /
    "warangal_road_network.graphml"
)

G = ox.load_graphml(graph_path)
nodes, edges = ox.graph_to_gdfs(G)

# Weather grid coordinates
weather_coords = weather[["latitude", "longitude"]].to_numpy()

# Road node coordinates
road_coords = nodes[["y", "x"]].to_numpy()

# Find nearest weather point for every road node
tree = cKDTree(weather_coords)

distances, indices = tree.query(road_coords)

# Approximate distance in kilometres
latitudes = road_coords[:, 0]
km_per_degree_lat = 111.0
km_per_degree_lon = 111.0 * np.cos(np.radians(latitudes))

lat_diff = (
    weather_coords[indices, 0] - road_coords[:, 0]
) * km_per_degree_lat

lon_diff = (
    weather_coords[indices, 1] - road_coords[:, 1]
) * km_per_degree_lon

distances_km = np.sqrt(lat_diff**2 + lon_diff**2)

print("\n========== WEATHER COVERAGE ANALYSIS ==========")

print("Road nodes:", len(nodes))
print("Weather points:", len(weather))

print("\nNearest weather point distance (km):")
print(pd.Series(distances_km).describe())

print("\nNodes within distance:")
for limit in [5, 10, 25, 50, 100]:
    count = np.sum(distances_km <= limit)
    print(f"{limit} km: {count} ({count/len(nodes)*100:.2f}%)")

print("\n========== ANALYSIS COMPLETED ==========")
