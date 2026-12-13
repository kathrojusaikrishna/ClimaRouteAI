
import osmnx as ox
import pandas as pd
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

GRAPH_FILE = (
    PROJECT_ROOT / "dataset" / "processed" /
    "warangal_road_network.graphml"
)

OUTPUT_FILE = (
    PROJECT_ROOT / "dataset" / "raw" /
    "warangal_weather_grid.csv"
)

# Load road network
G = ox.load_graphml(GRAPH_FILE)
nodes, edges = ox.graph_to_gdfs(G)

# Get road network boundaries
north = nodes["y"].max()
south = nodes["y"].min()
east = nodes["x"].max()
west = nodes["x"].min()

# Generate local weather grid
SPACING = 0.05

latitudes = np.arange(south, north + SPACING, SPACING)
longitudes = np.arange(west, east + SPACING, SPACING)

points = []

for lat in latitudes:
    for lon in longitudes:
        points.append({
            "latitude": round(float(lat), 5),
            "longitude": round(float(lon), 5)
        })

weather_grid = pd.DataFrame(points)
weather_grid.insert(
    0, "point_id",
    [f"warangal_{i:04d}" for i in range(len(weather_grid))]
)

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
weather_grid.to_csv(OUTPUT_FILE, index=False)

print("\n========== WARANGAL WEATHER GRID ==========")
print("Road network bounds:")
print("North:", north)
print("South:", south)
print("East:", east)
print("West:", west)

print("\nGrid spacing:", SPACING, "degrees")
print("Total weather points:", len(weather_grid))
print("Saved to:", OUTPUT_FILE)
