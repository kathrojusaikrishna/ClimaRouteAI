
import osmnx as ox
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.neighbors import BallTree

PROJECT_ROOT = Path(__file__).resolve().parents[2]

GRAPH_FILE = (
    PROJECT_ROOT
    / "dataset/processed/warangal_expanded_road_network.graphml"
)

WEATHER_FILE = (
    PROJECT_ROOT
    / "dataset/live/warangal_weather_predictions.csv"
)

EARTH_RADIUS_KM = 6371.0088

print("\n========== WEATHER CELL DISTANCE ANALYSIS ==========")

G = ox.load_graphml(GRAPH_FILE)
weather = pd.read_csv(WEATHER_FILE)

# Road node coordinates
nodes = pd.DataFrame.from_dict(
    dict(G.nodes(data=True)),
    orient="index"
)

node_coords = nodes[["y", "x"]].to_numpy(dtype=float)

# Unique weather cell coordinates
weather_cells = weather[
    ["latitude", "longitude"]
].drop_duplicates()

weather_coords = weather_cells[
    ["latitude", "longitude"]
].to_numpy(dtype=float)

if len(weather_coords) == 0:
    raise ValueError("No weather cells found.")

# BallTree expects coordinates in radians: latitude, longitude
tree = BallTree(
    np.radians(weather_coords),
    metric="haversine"
)

distances, indices = tree.query(
    np.radians(node_coords),
    k=1
)

distances_km = distances[:, 0] * EARTH_RADIUS_KM

nodes["nearest_weather_distance_km"] = distances_km

print("\n========== DISTANCE STATISTICS ==========")

print("Road nodes:", len(nodes))
print("Weather cells:", len(weather_coords))

for percentile in [50, 75, 90, 95, 99, 100]:
    print(
        f"P{percentile}: "
        f"{np.percentile(distances_km, percentile):.2f} km"
    )

print("\n========== COVERAGE THRESHOLDS ==========")

for threshold in [5, 8, 10, 15, 20]:
    covered = distances_km <= threshold

    print(
        f"Within {threshold:2d} km: "
        f"{covered.sum():,} nodes "
        f"({covered.mean() * 100:.2f}%)"
    )

print("\n========== SELECTED LOCATIONS ==========")

locations = {
    "Origin": (18.0030411, 79.5553818),
    "Destination": (17.9907956, 79.5343895),
}

for name, (lat, lon) in locations.items():

    query = np.radians([[lat, lon]])

    distance, index = tree.query(query, k=1)

    nearest_cell = weather_coords[index[0, 0]]

    print(f"\n{name}")
    print(f"Nearest weather cell: {nearest_cell}")
    print(
        f"Distance: "
        f"{distance[0, 0] * EARTH_RADIUS_KM:.2f} km"
    )

print("\n========== ANALYSIS COMPLETED ==========")
