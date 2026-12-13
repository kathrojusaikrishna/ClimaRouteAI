
import sys
from pathlib import Path
from itertools import islice

import networkx as nx
import osmnx as ox
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.comfort.predict_comfort import predict_comfort


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

GRAPH_PATH = PROJECT_ROOT / "dataset/processed/warangal_weather_road_network.graphml"
MAPPING_PATH = PROJECT_ROOT / "dataset/processed/warangal_node_weather_mapping.csv"
CELLS_PATH = PROJECT_ROOT / "dataset/live/warangal_unique_weather_cells.csv"
WEATHER_PATH = PROJECT_ROOT / "dataset/live/warangal_weather_predictions.csv"

OUTPUT_DIR = PROJECT_ROOT / "reports/routing"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ORIGIN = 2685169269
DESTINATION = 4192841054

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


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("\n========== DIVERSE ROUTE GENERATION ==========")

G = ox.load_graphml(GRAPH_PATH)

mapping = pd.read_csv(MAPPING_PATH)
cells = pd.read_csv(CELLS_PATH)
weather = pd.read_csv(WEATHER_PATH)

mapping["node_id"] = pd.to_numeric(mapping["node_id"]).astype(int)

if ORIGIN not in G or DESTINATION not in G:
    raise ValueError("Origin or destination node not found in graph.")

print("Graph nodes:", G.number_of_nodes())
print("Graph edges:", G.number_of_edges())


# --------------------------------------------------
# CREATE NODE -> WEATHER CELL MAPPING
# --------------------------------------------------

node_to_cell = dict(
    zip(mapping["node_id"], mapping["weather_cell_id"].astype(str))
)

# Match predictions with unique weather cells
weather["lat_key"] = weather["latitude"].round(5)
weather["lon_key"] = weather["longitude"].round(5)

cells["lat_key"] = cells["returned_latitude"].round(5)
cells["lon_key"] = cells["returned_longitude"].round(5)

weather = weather.merge(
    cells[
        ["weather_cell_id", "lat_key", "lon_key"]
    ],
    on=["lat_key", "lon_key"],
    how="inner"
)

weather = weather.drop_duplicates("weather_cell_id")

print("Matched weather cells:", len(weather))


# --------------------------------------------------
# BUILD SIMPLE DIRECTED GRAPH
# --------------------------------------------------

# NetworkX shortest_simple_paths does not support MultiDiGraph.
# Keep the fastest parallel edge between each pair of nodes.

H = nx.DiGraph()
H.add_nodes_from(G.nodes(data=True))

for u, v, key, data in G.edges(keys=True, data=True):

    travel_time = data.get("travel_time_minutes")
    distance = data.get("length")

    if travel_time is None or distance is None:
        continue

    travel_time = float(travel_time)
    distance = float(distance)

    if not np.isfinite(travel_time) or travel_time <= 0:
        continue

    if not H.has_edge(u, v) or travel_time < H[u][v]["travel_time"]:
        H.add_edge(
            u,
            v,
            travel_time=travel_time,
            distance=distance
        )

print("Routing graph nodes:", H.number_of_nodes())
print("Routing graph edges:", H.number_of_edges())


# --------------------------------------------------
# GENERATE CANDIDATE ROUTES
# --------------------------------------------------

print(f"\nGenerating up to {K} shortest routes...")

route_generator = nx.shortest_simple_paths(
    H,
    ORIGIN,
    DESTINATION,
    weight="travel_time"
)

routes = list(islice(route_generator, K))

print("Routes generated:", len(routes))


# --------------------------------------------------
# ANALYZE ROUTES FOR EACH PROFILE
# --------------------------------------------------

all_results = []

for profile_name, preferences in PROFILES.items():

    print(f"\n========== {profile_name} ==========")

    cell_scores = {}

    for _, row in weather.iterrows():

        weather_data = {
            "apparent_temperature": row["apparent_temperature"],
            "precipitation": row["precipitation"],
            "wind_gusts_10m": row["wind_gusts_10m"],
        }

        score = get_score(
            predict_comfort(weather_data, preferences)
        )

        cell_scores[str(row["weather_cell_id"])] = score

    node_scores = {
        node: cell_scores.get(cell)
        for node, cell in node_to_cell.items()
    }

    profile_results = []

    for route_number, path in enumerate(routes, start=1):

        total_time = 0.0
        total_distance = 0.0
        weighted_comfort = 0.0
        minimum_comfort = 100.0
        valid = True

        route_cells = set()

        for node in path:
            cell = node_to_cell.get(int(node))
            if cell is not None:
                route_cells.add(str(cell))

        for u, v in zip(path[:-1], path[1:]):

            edge = H[u][v]

            score_u = node_scores.get(int(u))
            score_v = node_scores.get(int(v))

            if score_u is None or score_v is None:
                valid = False
                break

            edge_comfort = (score_u + score_v) / 2

            travel_time = edge["travel_time"]

            total_time += travel_time
            total_distance += edge["distance"]

            weighted_comfort += edge_comfort * travel_time
            minimum_comfort = min(minimum_comfort, edge_comfort)

        if not valid or total_time == 0:
            continue

        average_comfort = weighted_comfort / total_time

        profile_results.append({
            "profile": profile_name,
            "route_number": route_number,
            "time_minutes": total_time,
            "distance_km": total_distance / 1000,
            "average_comfort": average_comfort,
            "minimum_comfort": minimum_comfort,
            "weather_cells": len(route_cells),
            "path": path,
        })

    df = pd.DataFrame(profile_results)

    if df.empty:
        print("No valid routes.")
        continue

    all_results.extend(profile_results)

    fastest = df.loc[df["time_minutes"].idxmin()]
    best_comfort = df.loc[df["average_comfort"].idxmax()]
    most_diverse = df.loc[df["weather_cells"].idxmax()]

    print("\nFASTEST ROUTE")
    print(f"Time: {fastest['time_minutes']:.3f} min")
    print(f"Distance: {fastest['distance_km']:.3f} km")
    print(f"Comfort: {fastest['average_comfort']:.3f}")
    print(f"Weather cells: {int(fastest['weather_cells'])}")

    print("\nBEST COMFORT ROUTE")
    print(f"Route number: {int(best_comfort['route_number'])}")
    print(f"Time: {best_comfort['time_minutes']:.3f} min")
    print(f"Distance: {best_comfort['distance_km']:.3f} km")
    print(f"Comfort: {best_comfort['average_comfort']:.3f}")
    print(f"Minimum comfort: {best_comfort['minimum_comfort']:.3f}")
    print(f"Weather cells: {int(best_comfort['weather_cells'])}")

    print("\nMOST GEOGRAPHICALLY DIVERSE ROUTE")
    print(f"Route number: {int(most_diverse['route_number'])}")
    print(f"Time: {most_diverse['time_minutes']:.3f} min")
    print(f"Distance: {most_diverse['distance_km']:.3f} km")
    print(f"Comfort: {most_diverse['average_comfort']:.3f}")
    print(f"Weather cells: {int(most_diverse['weather_cells'])}")

    print("\nTOP 10 ROUTES BY COMFORT")

    print(
        df.sort_values("average_comfort", ascending=False)[
            [
                "route_number",
                "time_minutes",
                "distance_km",
                "average_comfort",
                "minimum_comfort",
                "weather_cells",
            ]
        ].head(10).round(3).to_string(index=False)
    )

    print("\nTOP 10 ROUTES BY WEATHER CELL DIVERSITY")

    print(
        df.sort_values(
            ["weather_cells", "average_comfort"],
            ascending=[False, False]
        )[
            [
                "route_number",
                "time_minutes",
                "distance_km",
                "average_comfort",
                "minimum_comfort",
                "weather_cells",
            ]
        ].head(10).round(3).to_string(index=False)
    )


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

if all_results:

    output = pd.DataFrame(all_results)

    # Store paths as strings for CSV export
    output["path"] = output["path"].apply(
        lambda path: "->".join(map(str, path))
    )

    output_path = OUTPUT_DIR / "diverse_route_candidates.csv"
    output.to_csv(output_path, index=False)

    print(f"\nSaved results: {output_path}")

print("\n========== COMPLETED ==========")
