
import osmnx as ox
import networkx as nx
import pandas as pd

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

GRAPH_FILE = (
    PROJECT_ROOT
    / "dataset/processed/warangal_expanded_road_network.graphml"
)

WEATHER_FILE = (
    PROJECT_ROOT
    / "dataset/processed/warangal_expanded_nodes_with_weather.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "dataset/processed/warangal_expanded_weather_road_network.graphml"
)

SPEEDS = {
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
    "steps": 2,
    "bridleway": 8,
}

DEFAULT_SPEED = 15

print("\n========== ENRICH EXPANDED ROAD GRAPH ==========")

G = ox.load_graphml(GRAPH_FILE)
weather = pd.read_csv(WEATHER_FILE)

weather = weather.set_index("node_id")

# Attach weather attributes to every graph node.
for node, data in G.nodes(data=True):

    if node not in weather.index:
        raise ValueError(f"Missing weather data for node {node}")

    row = weather.loc[node]

    for column in [
        "apparent_temperature",
        "wind_speed_10m",
        "wind_gusts_10m",
        "relative_humidity_2m",
        "precipitation",
        "rain_probability",
        "rain_predicted",
        "comfort_score",
        "weather_distance_km",
        "weather_coverage_valid",
    ]:
        data[column] = row[column]

# Calculate edge-level attributes.
for u, v, key, data in G.edges(keys=True, data=True):

    highway = data.get("highway", "unclassified")

    if isinstance(highway, list):
        road_type = highway[0]
    else:
        road_type = highway

    speed = SPEEDS.get(road_type, DEFAULT_SPEED)

    length = float(data.get("length", 0))

    travel_time = (length / 1000) / speed * 60

    source = G.nodes[u]
    target = G.nodes[v]

    # Conservative validity: both endpoint weather assignments
    # must be within the accepted 10 km distance.
    weather_valid = (
        bool(source["weather_coverage_valid"])
        and bool(target["weather_coverage_valid"])
    )

    comfort = (
        float(source["comfort_score"])
        + float(target["comfort_score"])
    ) / 2

    weather_cost = (
        travel_time * (100 - comfort) / 100
        if weather_valid
        else float("inf")
    )

    data["assumed_speed_kmh"] = speed
    data["travel_time_minutes"] = travel_time
    data["comfort_score"] = comfort
    data["weather_valid"] = weather_valid
    data["weather_cost"] = weather_cost

# Save a separate candidate graph.
ox.save_graphml(G, OUTPUT_FILE)

print("\n========== VALIDATION ==========")
print("Nodes:", G.number_of_nodes())
print("Edges:", G.number_of_edges())

valid_nodes = sum(
    bool(data["weather_coverage_valid"])
    for _, data in G.nodes(data=True)
)

valid_edges = sum(
    bool(data["weather_valid"])
    for _, _, _, data in G.edges(keys=True, data=True)
)

print("Weather-valid nodes:", valid_nodes)
print("Weather-invalid nodes:", G.number_of_nodes() - valid_nodes)
print("Weather-valid edges:", valid_edges)
print("Weather-invalid edges:", G.number_of_edges() - valid_edges)

print("\nSaved:", OUTPUT_FILE)
print("\n========== COMPLETED ==========")
