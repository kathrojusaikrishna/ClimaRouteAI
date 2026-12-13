
import networkx as nx
import osmnx as ox
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

GRAPH_FILE = ROOT / "dataset/processed/warangal_weather_road_network.graphml"
MAPPING_FILE = ROOT / "dataset/processed/warangal_node_weather_mapping.csv"

G = ox.load_graphml(GRAPH_FILE)

largest_scc = max(nx.strongly_connected_components(G), key=len)
G = G.subgraph(largest_scc).copy()

ORIGIN = 2685169269
DESTINATION = 4192841054

mapping = pd.read_csv(MAPPING_FILE)

node_to_cell = dict(
    zip(mapping["node_id"], mapping["weather_cell_id"])
)

# Build fastest-edge graph
D = nx.DiGraph()
D.add_nodes_from(G.nodes(data=True))

for u, v, key, data in G.edges(keys=True, data=True):

    travel_time = float(data["travel_time_minutes"])

    if (
        not D.has_edge(u, v)
        or travel_time < D[u][v]["travel_time"]
    ):
        D.add_edge(
            u, v,
            travel_time=travel_time,
            comfort=float(data["comfort_score"]),
            distance=float(data["length"]),
            apparent_temperature=float(data["apparent_temperature"]),
            wind_speed=float(data["wind_speed_10m"]),
            wind_gusts=float(data["wind_gusts_10m"])
        )

path = nx.shortest_path(
    D, ORIGIN, DESTINATION, weight="travel_time"
)

records = []

for u, v in zip(path[:-1], path[1:]):

    edge = D[u][v]

    records.append({
        "weather_cell_id": node_to_cell.get(u, "unknown"),
        "travel_time": edge["travel_time"],
        "distance_km": edge["distance"] / 1000,
        "comfort": edge["comfort"],
        "apparent_temperature": edge["apparent_temperature"],
        "wind_speed": edge["wind_speed"],
        "wind_gusts": edge["wind_gusts"]
    })

df = pd.DataFrame(records)

print("\n========== ROUTE WEATHER PROFILE ==========")

summary = df.groupby("weather_cell_id").agg(
    road_segments=("comfort", "count"),
    distance_km=("distance_km", "sum"),
    travel_time=("travel_time", "sum"),
    average_comfort=("comfort", "mean"),
    min_comfort=("comfort", "min"),
    max_comfort=("comfort", "max"),
    apparent_temperature=("apparent_temperature", "mean"),
    wind_speed=("wind_speed", "mean"),
    wind_gusts=("wind_gusts", "mean")
)

print(summary.round(3).to_string())

print("\n========== OVERALL ROUTE ==========")

total_distance = df["distance_km"].sum()
total_time = df["travel_time"].sum()

weighted_comfort = (
    (df["comfort"] * df["travel_time"]).sum()
    / total_time
)

print("Total distance:", round(total_distance, 3), "km")
print("Total time:", round(total_time, 3), "min")
print("Time-weighted comfort:", round(weighted_comfort, 3))

print("\n========== CELL CONTRIBUTION ==========")

df["time_percentage"] = (
    df["travel_time"] / total_time * 100
)

cell_contribution = df.groupby("weather_cell_id").apply(
    lambda group: pd.Series({
        "travel_time": group["travel_time"].sum(),
        "time_percentage": group["time_percentage"].sum(),
        "weighted_comfort": (
            (group["comfort"] * group["travel_time"]).sum()
            / group["travel_time"].sum()
        )
    })
)

print(cell_contribution.round(3).to_string())
