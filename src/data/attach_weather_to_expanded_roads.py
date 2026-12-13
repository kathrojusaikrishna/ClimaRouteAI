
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

OUTPUT_FILE = (
    PROJECT_ROOT
    / "dataset/processed/warangal_expanded_nodes_with_weather.csv"
)

MAX_WEATHER_DISTANCE_KM = 10.0
EARTH_RADIUS_KM = 6371.0088

print("\n========== ATTACH WEATHER TO EXPANDED ROADS ==========")

G = ox.load_graphml(GRAPH_FILE)
weather = pd.read_csv(WEATHER_FILE)

weather = weather.drop_duplicates(
    subset=["latitude", "longitude"]
).reset_index(drop=True)

weather_coords = weather[
    ["latitude", "longitude"]
].to_numpy(dtype=float)

tree = BallTree(
    np.radians(weather_coords),
    metric="haversine"
)

node_ids = []
node_coords = []

for node_id, data in G.nodes(data=True):
    node_ids.append(node_id)
    node_coords.append([
        float(data["y"]),
        float(data["x"])
    ])

node_coords = np.array(node_coords)

distances, indices = tree.query(
    np.radians(node_coords),
    k=1
)

distances_km = distances[:, 0] * EARTH_RADIUS_KM
nearest_weather = weather.iloc[indices[:, 0]].reset_index(drop=True)

result = pd.DataFrame({
    "node_id": node_ids,
    "latitude": node_coords[:, 0],
    "longitude": node_coords[:, 1],
    "weather_distance_km": distances_km
})

weather_columns = [
    "apparent_temperature",
    "wind_speed_10m",
    "wind_gusts_10m",
    "relative_humidity_2m",
    "precipitation",
    "rain_probability",
    "rain_predicted",
    "comfort_score"
]

for column in weather_columns:
    result[column] = nearest_weather[column].values

# Flag distant weather assignments rather than hiding them.
result["weather_coverage_valid"] = (
    result["weather_distance_km"] <= MAX_WEATHER_DISTANCE_KM
)

result.to_csv(OUTPUT_FILE, index=False)

print("\n========== VALIDATION ==========")
print("Road nodes:", len(result))
print("Weather cells:", len(weather))
print(
    "Valid assignments:",
    result["weather_coverage_valid"].sum()
)
print(
    "Distant assignments:",
    (~result["weather_coverage_valid"]).sum()
)
print(
    "Maximum weather distance:",
    round(result["weather_distance_km"].max(), 2),
    "km"
)
print(
    "Mean weather distance:",
    round(result["weather_distance_km"].mean(), 2),
    "km"
)

print("\nSaved:", OUTPUT_FILE)
print("\n========== COMPLETED ==========")
