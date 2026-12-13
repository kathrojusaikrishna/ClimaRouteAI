
import osmnx as ox
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

GRAPH_FILE = ROOT / "dataset/processed/warangal_weather_road_network.graphml"

G = ox.load_graphml(GRAPH_FILE)

print("\n========== NODE ATTRIBUTE INSPECTION ==========")

for node, data in list(G.nodes(data=True))[:5]:
    print("\nNode ID:", node)
    print("Attributes:", data)

print("\n========== GRAPH CRS ==========")
print(G.graph.get("crs"))

print("\n========== INSPECTION COMPLETED ==========")
