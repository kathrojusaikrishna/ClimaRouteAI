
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


def compressed_cells(path, node_to_cell):
    sequence = []

    for node in path:
        cell = node_to_cell.get(int(node))

        if cell is not None:
            if not sequence or sequence[-1] != cell:
                sequence.append(cell)

    return sequence


print("\n========== ROUTE PATH DIVERSITY ANALYSIS ==========")

G = ox.load_graphml(GRAPH_PATH)

mapping = pd.read_csv(MAPPING_PATH)
cells = pd.read_csv(CELLS_PATH)
weather = pd.read_csv(WEATHER_PATH)

mapping["node_id"] = pd.to_numeric(mapping["node_id"]).astype(int)
mapping["weather_cell_id"] = mapping["weather_cell_id"].astype(str)

node_to_cell = dict(
    zip(mapping["node_id"], mapping["weather_cell_id"])
)

# Match weather predictions with cells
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

# Prepare road node coordinates
node_ids = []
coordinates = []

for node, data in G.nodes(data=True):
    node_ids.append(int(node))
    coordinates.append([float(data["y"]), float(data["x"])])

tree = cKDTree(np.array(coordinates))


def nearest_node(lat, lon):
    _, index = tree.query([lat, lon])
    return node_ids[index]


# Build simple directed graph
H = nx.DiGraph()
H.add_nodes_from(G.nodes(data=True))

for u, v, key, data in G.edges(keys=True, data=True):

    if "travel_time_minutes" not in data or "length" not in data:
        continue

    time = float(data["travel_time_minutes"])
    distance = float(data["length"])

    if time <= 0 or not np.isfinite(time):
        continue

    if not H.has_edge(u, v) or time < H[u][v]["travel_time"]:
        H.add_edge(
            u, v,
            travel_time=time,
            distance=distance
        )


for profile_name, preferences in PROFILES.items():

    print(f"\n========== {profile_name} ==========")

    # Calculate cell comfort
    cell_scores = {}

    for _, row in weather.iterrows():

        score = predict_comfort(
            {
                "apparent_temperature": row["apparent_temperature"],
                "precipitation": row["precipitation"],
                "wind_gusts_10m": row["wind_gusts_10m"],
            },
            preferences
        )

        cell_scores[row["weather_cell_id"]] = get_score(score)

    weather["comfort_score"] = weather["weather_cell_id"].map(cell_scores)

    best_cell = weather.loc[weather["comfort_score"].idxmax()]
    worst_cell = weather.loc[weather["comfort_score"].idxmin()]

    origin = nearest_node(best_cell["latitude"], best_cell["longitude"])
    destination = nearest_node(worst_cell["latitude"], worst_cell["longitude"])

    print("Origin cell:", best_cell["weather_cell_id"])
    print("Destination cell:", worst_cell["weather_cell_id"])

    if not nx.has_path(H, origin, destination):
        print("No route found.")
        continue

    routes = list(islice(
        nx.shortest_simple_paths(
            H, origin, destination, weight="travel_time"
        ),
        K
    ))

    results = []

    for number, path in enumerate(routes, start=1):

        total_time = 0
        weighted_comfort = 0
        minimum_comfort = 100
        valid = True

        for u, v in zip(path[:-1], path[1:]):

            cell_u = node_to_cell.get(int(u))
            cell_v = node_to_cell.get(int(v))

            score_u = cell_scores.get(cell_u)
            score_v = cell_scores.get(cell_v)

            if score_u is None or score_v is None:
                valid = False
                break

            edge = H[u][v]
            edge_comfort = (score_u + score_v) / 2

            total_time += edge["travel_time"]
            weighted_comfort += edge_comfort * edge["travel_time"]
            minimum_comfort = min(minimum_comfort, edge_comfort)

        if not valid or total_time == 0:
            continue

        sequence = compressed_cells(path, node_to_cell)

        results.append({
            "number": number,
            "path": path,
            "edges": set(zip(path[:-1], path[1:])),
            "time": total_time,
            "comfort": weighted_comfort / total_time,
            "minimum": minimum_comfort,
            "cells": sequence,
        })

    if not results:
        print("No valid routes.")
        continue

    fastest = min(results, key=lambda r: r["time"])
    best = max(results, key=lambda r: r["comfort"])

    unique_sequences = {
        tuple(r["cells"]) for r in results
    }

    common_edges = fastest["edges"]

    print("\nROUTE DIVERSITY")
    print("Candidate routes:", len(results))
    print("Unique weather-cell sequences:", len(unique_sequences))

    print("\nFASTEST ROUTE")
    print("Route:", fastest["number"])
    print("Time:", round(fastest["time"], 3))
    print("Comfort:", round(fastest["comfort"], 3))
    print("Cells:", " -> ".join(fastest["cells"]))

    print("\nBEST COMFORT ROUTE")
    print("Route:", best["number"])
    print("Time:", round(best["time"], 3))
    print("Comfort:", round(best["comfort"], 3))
    print("Cells:", " -> ".join(best["cells"]))

    overlap = len(common_edges & best["edges"])
    union = len(common_edges | best["edges"])

    overlap_percent = (
        100 * overlap / len(common_edges)
        if common_edges else 0
    )

    jaccard = 100 * overlap / union if union else 0

    print("\nPATH SIMILARITY")
    print(f"Fastest-route edges shared: {overlap_percent:.2f}%")
    print(f"Edge Jaccard similarity: {jaccard:.2f}%")

    print("\nTOP 5 DISTINCT WEATHER-CELL SEQUENCES")

    sequence_groups = {}

    for result in results:
        key = tuple(result["cells"])

        if key not in sequence_groups:
            sequence_groups[key] = []

        sequence_groups[key].append(result)

    ranked = sorted(
        sequence_groups.items(),
        key=lambda item: max(r["comfort"] for r in item[1]),
        reverse=True
    )

    for sequence, group in ranked[:5]:

        representative = max(
            group, key=lambda r: r["comfort"]
        )

        print(
            f"Routes: {len(group)}, "
            f"Best comfort: {representative['comfort']:.3f}, "
            f"Time: {representative['time']:.3f} min"
        )

        print("Cells:", " -> ".join(sequence))


print("\n========== COMPLETED ==========")
