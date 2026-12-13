
import sys
from pathlib import Path
from itertools import islice

import networkx as nx
import osmnx as ox
import pandas as pd
import numpy as np
from scipy.spatial import cKDTree

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.comfort.predict_comfort import predict_comfort


GRAPH_PATH = PROJECT_ROOT / "dataset/processed/warangal_weather_road_network.graphml"
MAPPING_PATH = PROJECT_ROOT / "dataset/processed/warangal_node_weather_mapping.csv"
CELLS_PATH = PROJECT_ROOT / "dataset/live/warangal_unique_weather_cells.csv"
WEATHER_PATH = PROJECT_ROOT / "dataset/live/warangal_weather_predictions.csv"

OUTPUT_PATH = PROJECT_ROOT / "reports/routing/cross_region_routes.csv"

K = 200

PROFILES = {
    "COLD SENSITIVE": {
        "preferred_temperature": 27,
        "cold_sensitivity": 0.95,
        "heat_sensitivity": 0.2,
        "rain_sensitivity": 0.8,
        "wind_gust_sensitivity": 0.5,
    },
    "HEAT SENSITIVE": {
        "preferred_temperature": 21,
        "cold_sensitivity": 0.2,
        "heat_sensitivity": 0.95,
        "rain_sensitivity": 0.8,
        "wind_gust_sensitivity": 0.5,
    },
    "WIND SENSITIVE": {
        "preferred_temperature": 25,
        "cold_sensitivity": 0.5,
        "heat_sensitivity": 0.5,
        "rain_sensitivity": 0.8,
        "wind_gust_sensitivity": 0.95,
    },
}


def get_score(result):
    if isinstance(result, pd.DataFrame):
        return float(result.iloc[0]["comfort_score"])
    if isinstance(result, pd.Series):
        return float(result["comfort_score"])
    if isinstance(result, dict):
        return float(result["comfort_score"])
    return float(result)


print("\n========== CROSS-REGION ROUTING ==========")

# Load graph and datasets
G = ox.load_graphml(GRAPH_PATH)

mapping = pd.read_csv(MAPPING_PATH)
cells = pd.read_csv(CELLS_PATH)
weather = pd.read_csv(WEATHER_PATH)

mapping["node_id"] = pd.to_numeric(mapping["node_id"]).astype(int)
mapping["weather_cell_id"] = mapping["weather_cell_id"].astype(str)

# Match predictions to unique weather cells
weather["lat_key"] = weather["latitude"].round(5)
weather["lon_key"] = weather["longitude"].round(5)

cells["lat_key"] = cells["returned_latitude"].round(5)
cells["lon_key"] = cells["returned_longitude"].round(5)

weather = weather.merge(
    cells[["weather_cell_id", "lat_key", "lon_key"]],
    on=["lat_key", "lon_key"],
    how="inner"
).drop_duplicates("weather_cell_id")

weather["weather_cell_id"] = weather["weather_cell_id"].astype(str)

# Build node-to-cell mapping
node_to_cell = dict(
    zip(mapping["node_id"], mapping["weather_cell_id"])
)

# Get road node coordinates
node_ids = []
node_coords = []

for node, data in G.nodes(data=True):
    node_ids.append(int(node))
    node_coords.append([float(data["y"]), float(data["x"])])

node_coords = np.array(node_coords)

# KDTree for nearest road node to a weather cell
tree = cKDTree(node_coords)


def nearest_road_node(latitude, longitude):
    _, index = tree.query([latitude, longitude])
    return node_ids[index]


# Build simple directed graph using fastest parallel edge
H = nx.DiGraph()
H.add_nodes_from(G.nodes(data=True))

for u, v, key, data in G.edges(keys=True, data=True):

    if "travel_time_minutes" not in data or "length" not in data:
        continue

    travel_time = float(data["travel_time_minutes"])
    distance = float(data["length"])

    if travel_time <= 0 or not np.isfinite(travel_time):
        continue

    if not H.has_edge(u, v) or travel_time < H[u][v]["travel_time"]:
        H.add_edge(
            u,
            v,
            travel_time=travel_time,
            distance=distance
        )

all_results = []

for profile_name, preferences in PROFILES.items():

    print(f"\n========== {profile_name} ==========")

    # Calculate personalized comfort for each weather cell
    cell_scores = {}

    for _, row in weather.iterrows():

        weather_data = {
            "apparent_temperature": row["apparent_temperature"],
            "precipitation": row["precipitation"],
            "wind_gusts_10m": row["wind_gusts_10m"],
        }

        cell_scores[row["weather_cell_id"]] = get_score(
            predict_comfort(weather_data, preferences)
        )

    weather["comfort_score"] = weather["weather_cell_id"].map(cell_scores)

    # Select the most comfortable and least comfortable cells
    best_cell = weather.loc[weather["comfort_score"].idxmax()]
    worst_cell = weather.loc[weather["comfort_score"].idxmin()]

    origin = nearest_road_node(
        best_cell["latitude"],
        best_cell["longitude"]
    )

    destination = nearest_road_node(
        worst_cell["latitude"],
        worst_cell["longitude"]
    )

    print("\nSELECTED JOURNEY")
    print("Origin cell:", best_cell["weather_cell_id"])
    print("Origin comfort:", round(best_cell["comfort_score"], 3))
    print("Destination cell:", worst_cell["weather_cell_id"])
    print("Destination comfort:", round(worst_cell["comfort_score"], 3))
    print("Origin road node:", origin)
    print("Destination road node:", destination)

    if origin == destination:
        print("Both weather cells map to the same road node. Skipping.")
        continue

    if not nx.has_path(H, origin, destination):
        print("No directed road path found. Skipping.")
        continue

    # Personalized score for every road node
    node_scores = {
        node: cell_scores.get(node_to_cell.get(int(node)))
        for node in H.nodes
    }

    # Generate candidate routes
    generator = nx.shortest_simple_paths(
        H,
        origin,
        destination,
        weight="travel_time"
    )

    routes = list(islice(generator, K))

    print("\nRoutes generated:", len(routes))

    results = []

    for route_number, path in enumerate(routes, start=1):

        total_time = 0.0
        total_distance = 0.0
        weighted_comfort = 0.0
        minimum_comfort = 100.0
        route_cells = set()

        valid = True

        for node in path:
            cell = node_to_cell.get(int(node))
            if cell is not None:
                route_cells.add(cell)

        for u, v in zip(path[:-1], path[1:]):

            score_u = node_scores.get(int(u))
            score_v = node_scores.get(int(v))

            if score_u is None or score_v is None:
                valid = False
                break

            edge = H[u][v]

            edge_comfort = (score_u + score_v) / 2
            travel_time = edge["travel_time"]

            total_time += travel_time
            total_distance += edge["distance"]
            weighted_comfort += edge_comfort * travel_time

            minimum_comfort = min(minimum_comfort, edge_comfort)

        if not valid or total_time == 0:
            continue

        results.append({
            "profile": profile_name,
            "route_number": route_number,
            "time_minutes": total_time,
            "distance_km": total_distance / 1000,
            "average_comfort": weighted_comfort / total_time,
            "minimum_comfort": minimum_comfort,
            "weather_cells": len(route_cells),
        })

    df = pd.DataFrame(results)

    if df.empty:
        print("No valid candidate routes.")
        continue

    fastest = df.loc[df["time_minutes"].idxmin()]
    best_comfort = df.loc[df["average_comfort"].idxmax()]
    most_diverse = df.loc[df["weather_cells"].idxmax()]

    print("\nFASTEST ROUTE")
    print(f"Time: {fastest['time_minutes']:.3f} min")
    print(f"Distance: {fastest['distance_km']:.3f} km")
    print(f"Comfort: {fastest['average_comfort']:.3f}")
    print(f"Weather cells: {int(fastest['weather_cells'])}")

    print("\nBEST COMFORT ROUTE")
    print(f"Route: {int(best_comfort['route_number'])}")
    print(f"Time: {best_comfort['time_minutes']:.3f} min")
    print(f"Distance: {best_comfort['distance_km']:.3f} km")
    print(f"Comfort: {best_comfort['average_comfort']:.3f}")
    print(f"Additional time: {best_comfort['time_minutes'] - fastest['time_minutes']:.3f} min")

    print("\nMOST DIVERSE ROUTE")
    print(f"Route: {int(most_diverse['route_number'])}")
    print(f"Weather cells: {int(most_diverse['weather_cells'])}")
    print(f"Time: {most_diverse['time_minutes']:.3f} min")
    print(f"Comfort: {most_diverse['average_comfort']:.3f}")

    print("\nTOP 5 BY COMFORT")
    print(
        df.sort_values("average_comfort", ascending=False)
        .head(5)
        .round(3)
        .to_string(index=False)
    )

    all_results.extend(results)


# Save all profile results
if all_results:
    output = pd.DataFrame(all_results)
    output.to_csv(OUTPUT_PATH, index=False)
    print("\nSaved:", OUTPUT_PATH)

print("\n========== COMPLETED ==========")
