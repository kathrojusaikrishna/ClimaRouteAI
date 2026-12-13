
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

# Build a simple graph and preserve node attributes
D = nx.DiGraph()
D.add_nodes_from(G.nodes(data=True))

for u, v, key, data in G.edges(keys=True, data=True):
    travel_time = float(data["travel_time_minutes"])

    if D.has_edge(u, v):
        if travel_time >= D[u][v]["travel_time"]:
            continue

    D.add_edge(
        u, v,
        travel_time=travel_time,
        distance=float(data["length"]),
        comfort=float(data["comfort_score"])
    )

# Weather-cell mapping
mapping = pd.read_csv(MAPPING_FILE)
node_to_cell = dict(
    zip(mapping["node_id"], mapping["weather_cell_id"])
)

# Select a connected pair 8-12 km apart
random.seed(42)
nodes = list(D.nodes(data=True))
selected_pair = None

for _ in range(10000):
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

    if 8 <= distance <= 12 and nx.has_path(D, origin, destination):
        selected_pair = (origin, destination, distance)
        break

if selected_pair is None:
    raise RuntimeError("No suitable connected pair found.")

origin, destination, straight_distance = selected_pair

print("\n========== LONG-DISTANCE ROUTE TEST ==========")
print("Origin:", origin)
print("Destination:", destination)
print("Straight-line distance (km):", round(straight_distance, 2))

paths = nx.shortest_simple_paths(
    D, origin, destination, weight="travel_time"
)

for i, path in enumerate(paths):
    if i == 5:
        break

    total_time = 0
    total_distance = 0
    weighted_comfort = 0
    cells = set()

    for u, v in zip(path[:-1], path[1:]):
        edge = D[u][v]

        total_time += edge["travel_time"]
        total_distance += edge["distance"]
        weighted_comfort += edge["comfort"] * edge["travel_time"]

        if u in node_to_cell:
            cells.add(node_to_cell[u])

    average_comfort = weighted_comfort / total_time if total_time else 0

    print(f"\nRoute {i + 1}")
    print("Nodes:", len(path))
    print("Distance (km):", round(total_distance / 1000, 3))
    print("Travel time (min):", round(total_time, 2))
    print("Average comfort:", round(average_comfort, 3))
    print("Unique weather cells:", len(cells))
    print("Weather cells:", sorted(cells))

print("\n========== TEST COMPLETED ==========")
