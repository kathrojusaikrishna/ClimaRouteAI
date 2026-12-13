
import osmnx as ox
import pandas as pd
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

GRAPH_FILE = PROJECT_ROOT / "dataset/processed/warangal_largest_component.graphml"
NODES_FILE = PROJECT_ROOT / "dataset/processed/warangal_nodes_with_weather.csv"
OUTPUT_FILE = PROJECT_ROOT / "dataset/processed/warangal_weather_road_network.graphml"

print("Loading road network...")
G = ox.load_graphml(GRAPH_FILE)

print("Loading node weather data...")
nodes = pd.read_csv(NODES_FILE)

# Weather attributes to attach to graph nodes.
weather_columns = [
    "comfort_score",
    "apparent_temperature",
    "wind_speed_10m",
    "wind_gusts_10m",
    "relative_humidity_2m",
    "precipitation",
    "rain_probability"
]

node_weather = nodes.set_index("node_id")

# Attach weather data to each graph node.
for node_id, data in G.nodes(data=True):
    if node_id not in node_weather.index:
        raise ValueError(f"Missing weather data for node {node_id}")

    weather = node_weather.loc[node_id]

    for col in weather_columns:
        data[col] = float(weather[col])

# Estimated average speeds in km/h.
# These are assumptions, NOT live traffic speeds.
ROAD_SPEEDS = {
    "motorway": 70,
    "trunk": 60,
    "primary": 50,
    "secondary": 40,
    "tertiary": 30,
    "residential": 25,
    "unclassified": 20,
    "living_street": 15,
    "service": 15,
    "track": 10,
    "path": 8,
    "cycleway": 12,
    "footway": 5,
    "pedestrian": 5,
    "steps": 2
}

def get_speed(highway):
    if isinstance(highway, list):
        speeds = [
            ROAD_SPEEDS[h]
            for h in highway
            if h in ROAD_SPEEDS
        ]
        return min(speeds) if speeds else 20

    return ROAD_SPEEDS.get(highway, 20)


print("Enriching road edges...")

for u, v, key, data in G.edges(keys=True, data=True):

    # Weather conditions at both endpoints.
    u_data = G.nodes[u]
    v_data = G.nodes[v]

    for col in weather_columns:
        data[col] = (
            float(u_data[col]) + float(v_data[col])
        ) / 2

    # Estimated travel time.
    length_m = float(data.get("length", 0))
    speed_kmh = get_speed(data.get("highway"))

    data["estimated_speed_kmh"] = speed_kmh

    data["travel_time_minutes"] = (
        length_m / 1000 / speed_kmh * 60
    )

    # Weather discomfort cost.
    data["weather_cost"] = (
        data["travel_time_minutes"]
        * (100 - data["comfort_score"]) / 100
    )

# Save enriched graph.
ox.save_graphml(G, OUTPUT_FILE)

print("\n========== EDGE ENRICHMENT SUMMARY ==========")
print("Nodes:", G.number_of_nodes())
print("Edges:", G.number_of_edges())

edge_df = pd.DataFrame([
    {
        "highway": data.get("highway"),
        "length": float(data.get("length", 0)),
        "speed": float(data["estimated_speed_kmh"]),
        "travel_time": float(data["travel_time_minutes"]),
        "comfort": float(data["comfort_score"]),
        "weather_cost": float(data["weather_cost"])
    }
    for _, _, _, data in G.edges(keys=True, data=True)
])

print("\nComfort statistics:")
print(edge_df["comfort"].describe())

print("\nEstimated speed statistics:")
print(edge_df["speed"].describe())

print("\nTotal estimated travel time across directed edges:",
      round(edge_df["travel_time"].sum(), 2), "minutes")

print("\nSaved:", OUTPUT_FILE)
