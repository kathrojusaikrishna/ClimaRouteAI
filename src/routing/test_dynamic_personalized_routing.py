
import sys
from pathlib import Path

import networkx as nx
import osmnx as ox
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.comfort.predict_comfort import predict_comfort

GRAPH_FILE = (
    ROOT / "dataset/processed/"
    "warangal_weather_road_network.graphml"
)

MAPPING_FILE = (
    ROOT / "dataset/processed/"
    "warangal_node_weather_mapping.csv"
)

CELLS_FILE = (
    ROOT / "dataset/live/"
    "warangal_unique_weather_cells.csv"
)

PREDICTIONS_FILE = (
    ROOT / "dataset/live/"
    "warangal_weather_predictions.csv"
)

ORIGIN = 2685169269
DESTINATION = 4192841054

LAMBDA = 5.0

profiles = {
    "Cold Sensitive": {
        "preferred_temperature": 27,
        "cold_sensitivity": 0.95,
        "heat_sensitivity": 0.2,
        "rain_sensitivity": 0.8,
        "wind_gust_sensitivity": 0.5
    },
    "Heat Sensitive": {
        "preferred_temperature": 21,
        "cold_sensitivity": 0.2,
        "heat_sensitivity": 0.95,
        "rain_sensitivity": 0.8,
        "wind_gust_sensitivity": 0.5
    },
    "Wind Sensitive": {
        "preferred_temperature": 25,
        "cold_sensitivity": 0.5,
        "heat_sensitivity": 0.5,
        "rain_sensitivity": 0.8,
        "wind_gust_sensitivity": 0.95
    }
}

# Load data
G = ox.load_graphml(GRAPH_FILE)

largest_scc = max(
    nx.strongly_connected_components(G),
    key=len
)

G = G.subgraph(largest_scc).copy()

mapping = pd.read_csv(MAPPING_FILE)
cells = pd.read_csv(CELLS_FILE)
weather = pd.read_csv(PREDICTIONS_FILE)

# Match predictions to weather cells
weather["latitude"] = weather["latitude"].round(5)
weather["longitude"] = weather["longitude"].round(5)

cells["returned_latitude"] = (
    cells["returned_latitude"].round(5)
)

cells["returned_longitude"] = (
    cells["returned_longitude"].round(5)
)

weather = weather.merge(
    cells,
    left_on=["latitude", "longitude"],
    right_on=["returned_latitude", "returned_longitude"],
    how="left",
    validate="one_to_one"
)

if weather["weather_cell_id"].isna().any():
    raise ValueError("Some weather predictions lack cell IDs.")

node_to_cell = dict(
    zip(mapping["node_id"], mapping["weather_cell_id"])
)

print("\n========== DYNAMIC PERSONALIZED ROUTING ==========")

# Calculate personalized comfort for each profile
for profile_name, preferences in profiles.items():

    cell_scores = {}

    for _, row in weather.iterrows():

        weather_input = {
            "apparent_temperature": row["apparent_temperature"],
            "precipitation": row["precipitation"],
            "wind_gusts_10m": row["wind_gusts_10m"]
        }

        result = predict_comfort(
            weather_input,
            preferences
        )

        if isinstance(result, pd.DataFrame):
            score = result.iloc[0]["comfort_score"]
        elif isinstance(result, pd.Series):
            score = result["comfort_score"]
        else:
            score = result

        cell_scores[row["weather_cell_id"]] = float(score)

    # Assign personalized scores to graph nodes
    node_scores = {}

    for node in G.nodes:
        cell_id = node_to_cell.get(node)

        if cell_id not in cell_scores:
            raise ValueError(
                f"Missing comfort prediction for node {node}"
            )

        node_scores[node] = cell_scores[cell_id]

    # Construct two graphs
    fastest_graph = nx.DiGraph()
    comfort_graph = nx.DiGraph()

    fastest_graph.add_nodes_from(G.nodes(data=True))
    comfort_graph.add_nodes_from(G.nodes(data=True))

    for u, v, key, data in G.edges(keys=True, data=True):

        travel_time = float(data["travel_time_minutes"])
        distance = float(data["length"])

        edge_comfort = (
            node_scores[u] + node_scores[v]
        ) / 2

        weather_cost = travel_time * (
            1 + LAMBDA * (100 - edge_comfort) / 100
        )

        edge_data = {
            "travel_time": travel_time,
            "distance": distance,
            "comfort": edge_comfort,
            "weather_cost": weather_cost
        }

        # Fastest path graph
        if (
            not fastest_graph.has_edge(u, v)
            or travel_time < fastest_graph[u][v]["travel_time"]
        ):
            fastest_graph.add_edge(u, v, **edge_data)

        # Personalized weather-cost graph
        if (
            not comfort_graph.has_edge(u, v)
            or weather_cost < comfort_graph[u][v]["weather_cost"]
        ):
            comfort_graph.add_edge(u, v, **edge_data)

    fastest_path = nx.shortest_path(
        fastest_graph,
        ORIGIN,
        DESTINATION,
        weight="travel_time"
    )

    comfort_path = nx.shortest_path(
        comfort_graph,
        ORIGIN,
        DESTINATION,
        weight="weather_cost"
    )

    def calculate_metrics(graph, path):

        total_time = 0
        total_distance = 0
        weighted_comfort = 0

        for u, v in zip(path[:-1], path[1:]):

            edge = graph[u][v]

            total_time += edge["travel_time"]
            total_distance += edge["distance"]

            weighted_comfort += (
                edge["comfort"] * edge["travel_time"]
            )

        return {
            "time": total_time,
            "distance": total_distance / 1000,
            "comfort": weighted_comfort / total_time
        }

    fast = calculate_metrics(fastest_graph, fastest_path)
    personalized = calculate_metrics(
        comfort_graph,
        comfort_path
    )

    print(f"\n========== {profile_name.upper()} ==========")

    print("\nFASTEST ROUTE")
    print("Time:", round(fast["time"], 3), "min")
    print("Distance:", round(fast["distance"], 3), "km")
    print("Comfort:", round(fast["comfort"], 3))

    print("\nPERSONALIZED WEATHER ROUTE")
    print("Time:", round(personalized["time"], 3), "min")
    print("Distance:", round(personalized["distance"], 3), "km")
    print("Comfort:", round(personalized["comfort"], 3))

    print("\nDIFFERENCE")
    print(
        "Additional time:",
        round(personalized["time"] - fast["time"], 3),
        "min"
    )

    print(
        "Comfort improvement:",
        round(personalized["comfort"] - fast["comfort"], 3)
    )

    print(
        "Different path:",
        fastest_path != comfort_path
    )

print("\n========== COMPLETED ==========")
