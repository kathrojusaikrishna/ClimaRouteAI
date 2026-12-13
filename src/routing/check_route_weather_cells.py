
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

mapping = pd.read_csv(MAPPING_FILE)

node_to_cell = dict(
    zip(mapping["node_id"], mapping["weather_cell_id"])
)

# Build a graph using minimum travel time for parallel edges
D = nx.DiGraph()
D.add_nodes_from(G.nodes)

for u, v, key, data in G.edges(keys=True, data=True):
    travel_time = float(data["travel_time_minutes"])

    if D.has_edge(u, v):
        if travel_time >= D[u][v]["travel_time"]:
            continue

    D.add_edge(u, v, travel_time=travel_time)

origin = ox.distance.nearest_nodes(
    G, X=79.5941, Y=17.9689
)

destination = ox.distance.nearest_nodes(
    G, X=79.6000, Y=17.9784
)

paths = nx.shortest_simple_paths(
    D, origin, destination, weight="travel_time"
)

print("\n========== ROUTE WEATHER-CELL COVERAGE ==========")

for i, path in enumerate(paths):
    if i == 5:
        break

    cells = [
        node_to_cell[node]
        for node in path
        if node in node_to_cell
    ]

    unique_cells = set(cells)

    print(f"\nRoute {i + 1}")
    print("Total nodes:", len(path))
    print("Unique weather cells:", len(unique_cells))
    print("Weather cells:", sorted(unique_cells))

print("\n========== CHECK COMPLETED ==========")
