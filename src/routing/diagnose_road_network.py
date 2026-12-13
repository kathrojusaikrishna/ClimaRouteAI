
import osmnx as ox
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

GRAPH_PATH = (
    PROJECT_ROOT
    / "dataset/processed/warangal_weather_road_network.graphml"
)

graph = ox.load_graphml(GRAPH_PATH)

print("\n========== ROAD NETWORK DIAGNOSTICS ==========")

print("CRS:", graph.graph.get("crs"))
print("Nodes:", graph.number_of_nodes())
print("Edges:", graph.number_of_edges())

xs = [float(data["x"]) for _, data in graph.nodes(data=True)]
ys = [float(data["y"]) for _, data in graph.nodes(data=True)]

print("\nGRAPH BOUNDS")
print("West:", min(xs))
print("East:", max(xs))
print("South:", min(ys))
print("North:", max(ys))

locations = {
    "Current origin": (18.0157290, 79.5777767),
    "Current destination": (17.9924097, 79.5380062),
    "Selected location": (18.0157433, 79.5778125),
    "Earlier origin": (17.8772681, 79.8044951),
    "Earlier destination": (17.9745559, 79.6037279),
}

for name, (lat, lon) in locations.items():

    node = ox.distance.nearest_nodes(
        graph,
        X=lon,
        Y=lat
    )

    data = graph.nodes[node]

    distance = ox.distance.great_circle(
        lat,
        lon,
        float(data["y"]),
        float(data["x"])
    )

    print(f"\n{name}")
    print("Selected:", lat, lon)
    print("Nearest node:", node)
    print("Node coordinates:", data["y"], data["x"])
    print("Distance:", round(distance, 2), "meters")
