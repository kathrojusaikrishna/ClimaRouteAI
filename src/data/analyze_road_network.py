
import osmnx as ox
import pandas as pd
from pathlib import Path
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parents[2]

GRAPH_FILE = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "warangal_road_network.graphml"
)

G = ox.load_graphml(GRAPH_FILE)

nodes, edges = ox.graph_to_gdfs(G)

print("\n========== ROAD NETWORK ANALYSIS ==========")

print("\n1. Graph information")
print("Nodes:", len(nodes))
print("Edges:", len(edges))
print("Total road length (km):", round(edges["length"].sum() / 1000, 2))

print("\n2. Road types")

road_types = Counter()

for highway in edges["highway"]:
    if isinstance(highway, list):
        road_types.update(highway)
    else:
        road_types.update([highway])

for road, count in road_types.most_common():
    print(f"{road}: {count}")

print("\n3. Edge attributes")
print(edges.columns.tolist())

print("\n4. Sample road segments")
print(edges[["length", "highway", "name"]].head(10))

print("\n========== ANALYSIS COMPLETED ==========")
