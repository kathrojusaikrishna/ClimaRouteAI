
import networkx as nx
import osmnx as ox
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

GRAPH_FILE = (
    PROJECT_ROOT / "dataset/processed/"
    "warangal_weather_road_network.graphml"
)

G = ox.load_graphml(GRAPH_FILE)

print("\n========== GRAPH CONNECTIVITY ==========")

# Analyze weakly connected components
weak_components = list(nx.weakly_connected_components(G))

# Analyze strongly connected components
strong_components = list(nx.strongly_connected_components(G))

largest_weak = max(weak_components, key=len)
largest_strong = max(strong_components, key=len)

print("Total nodes:", G.number_of_nodes())
print("Total edges:", G.number_of_edges())

print("\nWeakly connected components:", len(weak_components))
print("Largest weak component:", len(largest_weak))

print("\nStrongly connected components:", len(strong_components))
print("Largest strong component:", len(largest_strong))

print(
    "Largest weak component coverage:",
    round(len(largest_weak) / G.number_of_nodes() * 100, 2),
    "%"
)

print("\n========== ANALYSIS COMPLETED ==========")
