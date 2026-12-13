
import osmnx as ox
import networkx as nx
from pathlib import Path
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT / "dataset/processed"
    / "warangal_weather_road_network.graphml"
)

OUTPUT_FILE = (
    PROJECT_ROOT / "dataset/processed"
    / "warangal_driving_weather_graph.graphml"
)

print("Loading enriched road network...")
G = ox.load_graphml(INPUT_FILE)

# Road types explicitly excluded from driving.
EXCLUDED_TYPES = {
    "footway",
    "path",
    "pedestrian",
    "steps",
    "cycleway",
    "bridleway"
}

def is_drivable(highway):
    if isinstance(highway, list):
        return not all(h in EXCLUDED_TYPES for h in highway)

    return highway not in EXCLUDED_TYPES

# Retain only edges suitable for the driving baseline.
edges_to_remove = []

for u, v, key, data in G.edges(keys=True, data=True):
    highway = data.get("highway", "unknown")

    if not is_drivable(highway):
        edges_to_remove.append((u, v, key))

G.remove_edges_from(edges_to_remove)

# Remove isolated nodes.
G.remove_nodes_from(list(nx.isolates(G)))

# Keep the largest weakly connected component.
components = list(nx.weakly_connected_components(G))
largest_component = max(components, key=len)

G = G.subgraph(largest_component).copy()

# Recalculate graph statistics.
road_types = Counter()

for _, _, data in G.edges(data=True):
    highway = data.get("highway", "unknown")

    if isinstance(highway, list):
        highway = str(highway)

    road_types[highway] += 1

print("\n========== DRIVING GRAPH SUMMARY ==========")
print("Nodes:", G.number_of_nodes())
print("Edges:", G.number_of_edges())
print("Weak components:", nx.number_weakly_connected_components(G))
print("Strong components:", nx.number_strongly_connected_components(G))

print("\nRoad type distribution:")
for road_type, count in road_types.most_common():
    print(f"{road_type}: {count}")

ox.save_graphml(G, OUTPUT_FILE)

print("\nSaved:", OUTPUT_FILE)
