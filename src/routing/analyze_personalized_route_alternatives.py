
import sys
from pathlib import Path

import osmnx as ox
import networkx as nx
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.comfort.predict_comfort import predict_comfort


GRAPH_PATH = PROJECT_ROOT / "dataset/processed/warangal_weather_road_network.graphml"
MAPPING_PATH = PROJECT_ROOT / "dataset/processed/warangal_node_weather_mapping.csv"
CELLS_PATH = PROJECT_ROOT / "dataset/live/warangal_unique_weather_cells.csv"
WEATHER_PATH = PROJECT_ROOT / "dataset/live/warangal_weather_predictions.csv"

ORIGIN = 2685169269
DESTINATION = 4192841054

K = 50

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


print("\n========== PERSONALIZED ROUTE ALTERNATIVES ==========")

# Load data
G = ox.load_graphml(GRAPH_PATH)

mapping = pd.read_csv(MAPPING_PATH)
cells = pd.read_csv(CELLS_PATH)
weather = pd.read_csv(WEATHER_PATH)

# Normalize IDs
mapping["node_id"] = pd.to_numeric(mapping["node_id"]).astype(int)

# Match weather predictions with weather cells
weather = weather.merge(
    cells,
    left_on=["latitude", "longitude"],
    right_on=["returned_latitude", "returned_longitude"],
    how="inner"
)

weather["weather_cell_id"] = weather["weather_cell_id"].astype(str)

# Keep the latest prediction per cell
weather = weather.drop_duplicates("weather_cell_id")

# Create personalized cell scores
for profile_name, preferences in PROFILES.items():

    print(f"\n========== {profile_name} ==========")

    cell_scores = {}

    for _, row in weather.iterrows():

        weather_data = {
            "apparent_temperature": row["apparent_temperature"],
            "precipitation": row["precipitation"],
            "wind_gusts_10m": row["wind_gusts_10m"],
        }

        result = predict_comfort(weather_data, preferences)

        cell_scores[row["weather_cell_id"]] = get_score(result)

    # Map personalized scores to road nodes
    node_scores = dict(
        zip(mapping["node_id"], mapping["weather_cell_id"].map(cell_scores))
    )

    # Create graph with personalized edge costs
    H = nx.MultiDiGraph()
    H.add_nodes_from(G.nodes(data=True))

    for u, v, key, data in G.edges(keys=True, data=True):

        length = float(data["length"])
        travel_time = float(data["travel_time_minutes"])

        score_u = node_scores.get(int(u))
        score_v = node_scores.get(int(v))

        if pd.isna(score_u) or pd.isna(score_v):
            continue

        edge_comfort = (score_u + score_v) / 2

        H.add_edge(
            u,
            v,
            key=key,
            travel_time=travel_time,
            distance=length,
            comfort=edge_comfort,
        )

    # Convert parallel edges into a simple graph for routing
    simple = nx.DiGraph()
    simple.add_nodes_from(H.nodes(data=True))

    for u, v, data in H.edges(data=True):

        weight = data["travel_time"]
        comfort = data["comfort"]

        weather_cost = weight * (1 + 5 * (100 - comfort) / 100)

        if not simple.has_edge(u, v) or weight < simple[u][v]["travel_time"]:
            simple.add_edge(
                u, v,
                travel_time=weight,
                weather_cost=weather_cost,
                distance=data["distance"],
                comfort=comfort,
            )

    # Generate K shortest routes by travel time
    routes = []

    try:
        generator = nx.shortest_simple_paths(
            simple,
            ORIGIN,
            DESTINATION,
            weight="travel_time"
        )

        for path in generator:
            if len(routes) >= K:
                break

            routes.append(path)

    except (nx.NetworkXNoPath, nx.NodeNotFound) as e:
        print("Routing error:", e)
        continue

    if not routes:
        print("No routes found.")
        continue

    results = []

    for index, path in enumerate(routes, start=1):

        total_time = 0
        total_distance = 0
        weighted_comfort = 0

        for u, v in zip(path[:-1], path[1:]):

            edge = simple[u][v]

            total_time += edge["travel_time"]
            total_distance += edge["distance"]

            weighted_comfort += (
                edge["comfort"] * edge["travel_time"]
            )

        average_comfort = (
            weighted_comfort / total_time if total_time else 0
        )

        results.append({
            "route": index,
            "time": total_time,
            "distance": total_distance / 1000,
            "comfort": average_comfort,
        })

    df = pd.DataFrame(results)

    fastest = df.loc[df["time"].idxmin()]
    best_comfort = df.loc[df["comfort"].idxmax()]

    print("\nFASTEST ROUTE")
    print(f"Time: {fastest['time']:.3f} min")
    print(f"Distance: {fastest['distance']:.3f} km")
    print(f"Comfort: {fastest['comfort']:.3f}")

    print("\nBEST COMFORT ROUTE")
    print(f"Route number: {int(best_comfort['route'])}")
    print(f"Time: {best_comfort['time']:.3f} min")
    print(f"Distance: {best_comfort['distance']:.3f} km")
    print(f"Comfort: {best_comfort['comfort']:.3f}")

    print("\nDIFFERENCE")
    print(
        f"Additional time: "
        f"{best_comfort['time'] - fastest['time']:.3f} min"
    )
    print(
        f"Comfort improvement: "
        f"{best_comfort['comfort'] - fastest['comfort']:.3f}"
    )

    print("\nTOP 5 ROUTES BY COMFORT")
    print(
        df.sort_values("comfort", ascending=False)
        .head(5)
        .round(3)
        .to_string(index=False)
    )

print("\n========== COMPLETED ==========")
