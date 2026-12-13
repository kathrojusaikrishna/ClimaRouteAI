
import osmnx as ox
import networkx as nx
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

GRAPH_FILE = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "warangal_road_network.graphml"
)

G = ox.load_graphml(GRAPH_FILE)

print("========== GRAPH CONNECTIVITY ==========")
print("Nodes:", G.number_of_nodes())
print("Edges:", G.number_of_edges())

weak_components = list(nx.weakly_connected_components(G))
strong_components = list(nx.strongly_connected_components(G))

largest_weak = max(weak_components, key=len)
largest_strong = max(strong_components, key=len)

print("\nWeak components:", len(weak_components))
print("Strong components:", len(strong_components))

print("\nLargest weak component:", len(largest_weak))
print(
    "Largest weak component percentage:",
    round(len(largest_weak) / G.number_of_nodes() * 100, 2)
)

print("\nLargest strong component:", len(largest_strong))
print(
    "Largest strong component percentage:",
    round(len(largest_strong) / G.number_of_nodes() * 100, 2)
)

G_largest = G.subgraph(largest_weak).copy()

OUTPUT_FILE = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "warangal_largest_component.graphml"
)

ox.save_graphml(G_largest, OUTPUT_FILE)

print("\nSaved largest weak component:")
print(OUTPUT_FILE)
print("Nodes:", G_largest.number_of_nodes())
print("Edges:", G_largest.number_of_edges())
