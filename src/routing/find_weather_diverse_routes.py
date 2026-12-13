
import networkx as nx
import osmnx as ox
import pandas as pd
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

GRAPH_FILE = ROOT / "dataset/processed/warangal_weather_road_network.graphml"
MAPPING_FILE = ROOT / "dataset/processed/warangal_node_weather_mapping.csv"

G = ox.load_graphml(GRAPH_FILE)

largest_scc = max(nx.strongly_connected_components(G), key=len)
G = G.subgraph(largest_scc).copy()

# Build graph using minimum travel-time parallel edge
D = nx.DiGraph()
D.add_nodes_from(G.nodes(data=True))

for u, v, key, data in G.edges(keys=True, data=True):
    travel_time = float(data["travel_time_minutes"])

    if not D.has_edge(u, v) or travel_time < D[u][v]["travel_time"]:
        D.add_edge(u, v, travel_time=travel_time)

mapping = pd.read_csv(MAPPING_FILE)
node_to_cell = dict(zip(mapping["node_id"], mapping["weather_cell_id"]))

random.seed(42)
nodes = list(D.nodes(data=True))

best_pair = None
best_cell_count = 0

print("Searching for a route crossing at least 4 weather cells...")

for _ in range(500):

    origin, origin_data = random.choice(nodes)
    destination, destination_data = random.choice(nodes)

    if origin == destination:
        continue

    distance = ox.distance.great_circle(
        float(origin_data["y"]),
        float(origin_data["x"]),
        float(destination_data["y"]),
        float(destination_data["x"])
    ) / 1000

    if not 12 <= distance <= 25:
        continue

    try:
        path = nx.shortest_path(
            D, origin, destination, weight="travel_time"
        )
    except nx.NetworkXNoPath:
        continue

    cells = {
        node_to_cell[node]
        for node in path
        if node in node_to_cell
    }

    if len(cells) > best_cell_count:
        best_cell_count = len(cells)
        best_pair = (origin, destination, distance, cells)

    if best_cell_count >= 4:
        break

if best_pair is None:
    raise RuntimeError("No suitable connected route found.")

origin, destination, distance, cells = best_pair

print("\n========== SELECTED ROUTE ==========")
print("Origin:", origin)
print("Destination:", destination)
print("Straight-line distance (km):", round(distance, 2))
print("Weather cells crossed:", len(cells))
print("Cells:", sorted(cells))

print("\nOrigin coordinates:")
print(D.nodes[origin]["y"], D.nodes[origin]["x"])

print("\nDestination coordinates:")
print(D.nodes[destination]["y"], D.nodes[destination]["x"])

print("\n========== COMPLETED ==========")
