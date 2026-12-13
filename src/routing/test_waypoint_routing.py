
import sys
from pathlib import Path

import networkx as nx
import osmnx as ox
import pandas as pd
import numpy as np
from scipy.spatial import cKDTree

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


# --------------------------------------------------
# HELPERS
# --------------------------------------------------

def get_score(result):
    if isinstance(result, pd.DataFrame):
        return float(result.iloc[0]["comfort_score"])
    if isinstance(result, pd.Series):
        return float(result["comfort_score"])
    if isinstance(result, dict):
        return float(result["comfort_score"])
    return float(result)


def evaluate_path(path, graph, node_to_cell, cell_scores):

    total_time = 0.0
    total_distance = 0.0
    weighted_comfort = 0.0
    minimum_comfort = 100.0

    route_cells = []

    for node in path:
        cell = node_to_cell.get(int(node))

        if cell is not None:
            if not route_cells or route_cells[-1] != cell:
                route_cells.append(cell)

    for u, v in zip(path[:-1], path[1:]):

        cell_u = node_to_cell.get(int(u))
        cell_v = node_to_cell.get(int(v))

        score_u = cell_scores.get(cell_u)
        score_v = cell_scores.get(cell_v)

        if score_u is None or score_v is None:
            return None

        edge = graph[u][v]

        edge_time = edge["travel_time"]
        edge_distance = edge["distance"]

        edge_comfort = (score_u + score_v) / 2

        total_time += edge_time
        total_distance += edge_distance
        weighted_comfort += edge_comfort * edge_time

        minimum_comfort = min(minimum_comfort, edge_comfort)

    if total_time == 0:
        return None

    return {
        "time_minutes": total_time,
        "distance_km": total_distance / 1000,
        "average_comfort": weighted_comfort / total_time,
        "minimum_comfort": minimum_comfort,
        "weather_cells": len(set(route_cells)),
        "cell_sequence": " -> ".join(route_cells),
    }


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("\n========== WAYPOINT ROUTING EXPERIMENT ==========")

G = ox.load_graphml(GRAPH_PATH)

mapping = pd.read_csv(MAPPING_PATH)
cells = pd.read_csv(CELLS_PATH)
weather = pd.read_csv(WEATHER_PATH)

mapping["node_id"] = pd.to_numeric(mapping["node_id"]).astype(int)
mapping["weather_cell_id"] = mapping["weather_cell_id"].astype(str)

node_to_cell = dict(
    zip(mapping["node_id"], mapping["weather_cell_id"])
)

# Match weather predictions to unique weather cells
weather["lat_key"] = weather["latitude"].round(5)
weather["lon_key"] = weather["longitude"].round(5)

cells["lat_key"] = cells["returned_latitude"].round(5)
cells["lon_key"] = cells["returned_longitude"].round(5)

weather = weather.merge(
    cells[["weather_cell_id", "lat_key", "lon_key"]],
    on=["lat_key", "lon_key"],
    how="inner"
)

weather["weather_cell_id"] = weather["weather_cell_id"].astype(str)
weather = weather.drop_duplicates("weather_cell_id")

print("Weather cells matched:", len(weather))


# --------------------------------------------------
# BUILD SIMPLE DIRECTED GRAPH
# --------------------------------------------------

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


# --------------------------------------------------
# MAP WEATHER CELLS TO ROAD NODES
# --------------------------------------------------

node_ids = []
coordinates = []

for node, data in G.nodes(data=True):
    node_ids.append(int(node))
    coordinates.append([float(data["y"]), float(data["x"])])

tree = cKDTree(np.array(coordinates))


def nearest_road_node(latitude, longitude):
    _, index = tree.query([latitude, longitude])
    return node_ids[index]


weather["road_node"] = weather.apply(
    lambda row: nearest_road_node(row["latitude"], row["longitude"]),
    axis=1
)

# Keep one cell per road node to avoid duplicate waypoint candidates
weather = weather.drop_duplicates("road_node")

print("Unique road-node waypoints:", len(weather))


# --------------------------------------------------
# GENERATE WAYPOINT ROUTES
# --------------------------------------------------

all_results = []

for profile_name, preferences in PROFILES.items():

    print(f"\n========== {profile_name} ==========")

    # Calculate personalized comfort scores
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

    # Select journey endpoints using profile-specific extremes
    best_cell = weather.loc[weather["comfort_score"].idxmax()]
    worst_cell = weather.loc[weather["comfort_score"].idxmin()]

    origin = int(best_cell["road_node"])
    destination = int(worst_cell["road_node"])

    print("\nORIGIN:", best_cell["weather_cell_id"])
    print("DESTINATION:", worst_cell["weather_cell_id"])

    if origin == destination:
        print("Origin and destination are identical. Skipping.")
        continue

    if not nx.has_path(H, origin, destination):
        print("No directed route exists. Skipping.")
        continue

    # Direct fastest route
    direct_path = nx.shortest_path(
        H, origin, destination, weight="travel_time"
    )

    direct_metrics = evaluate_path(
        direct_path, H, node_to_cell, cell_scores
    )

    if direct_metrics is None:
        print("Could not evaluate direct route.")
        continue

    print("\nDIRECT FASTEST ROUTE")
    print(f"Time: {direct_metrics['time_minutes']:.3f} min")
    print(f"Distance: {direct_metrics['distance_km']:.3f} km")
    print(f"Comfort: {direct_metrics['average_comfort']:.3f}")
    print("Cells:", direct_metrics["cell_sequence"])

    candidates = []

    # Try every weather cell as an intermediate waypoint
    for _, waypoint_row in weather.iterrows():

        waypoint = int(waypoint_row["road_node"])
        waypoint_id = waypoint_row["weather_cell_id"]

        if waypoint in (origin, destination):
            continue

        try:
            first_leg = nx.shortest_path(
                H, origin, waypoint, weight="travel_time"
            )

            second_leg = nx.shortest_path(
                H, waypoint, destination, weight="travel_time"
            )

        except (nx.NetworkXNoPath, nx.NodeNotFound):
            continue

        # Join legs without duplicating waypoint
        path = first_leg + second_leg[1:]

        metrics = evaluate_path(
            path, H, node_to_cell, cell_scores
        )

        if metrics is None:
            continue

        # Skip routes identical to direct path
        if path == direct_path:
            continue

        candidates.append({
            "profile": profile_name,
            "waypoint": waypoint_id,
            "path": path,
            **metrics
        })

    if not candidates:
        print("No alternative waypoint routes found.")
        continue

    df = pd.DataFrame(candidates)

    # Remove duplicate road paths
    df = df.drop_duplicates(
        subset=["path"]
    ).reset_index(drop=True)

    df["extra_time_minutes"] = (
        df["time_minutes"] - direct_metrics["time_minutes"]
    )

    df["comfort_improvement"] = (
        df["average_comfort"] - direct_metrics["average_comfort"]
    )

    # Rank by comfort, then time
    best_route = df.sort_values(
        ["average_comfort", "time_minutes"],
        ascending=[False, True]
    ).iloc[0]

    print("\nWAYPOINT ROUTES GENERATED:", len(df))

    print("\nBEST WAYPOINT ROUTE")
    print("Waypoint:", best_route["waypoint"])
    print(f"Time: {best_route['time_minutes']:.3f} min")
    print(f"Distance: {best_route['distance_km']:.3f} km")
    print(f"Comfort: {best_route['average_comfort']:.3f}")
    print(f"Extra time: {best_route['extra_time_minutes']:.3f} min")
    print(f"Comfort improvement: {best_route['comfort_improvement']:.3f}")
    print("Weather cells:", best_route["weather_cells"])
    print("Sequence:", best_route["cell_sequence"])

    print("\nTOP 5 WAYPOINT ROUTES")

    print(
        df.sort_values(
            ["average_comfort", "time_minutes"],
            ascending=[False, True]
        )[
            [
                "waypoint",
                "time_minutes",
                "distance_km",
                "average_comfort",
                "minimum_comfort",
                "extra_time_minutes",
                "comfort_improvement",
                "weather_cells",
            ]
        ].head(5).round(3).to_string(index=False)
    )

    all_results.extend(
        df.drop(columns=["path"]).to_dict("records")
    )


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

if all_results:

    output = pd.DataFrame(all_results)

    output_path = OUTPUT_DIR / "waypoint_route_candidates.csv"

    output.to_csv(output_path, index=False)

    print("\nSaved:", output_path)

print("\n========== COMPLETED ==========")
