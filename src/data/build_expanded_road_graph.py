
import osmnx as ox
import networkx as nx
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OSM_FILE = PROJECT_ROOT / "dataset/raw/warangal_roads.osm"
OUTPUT_FILE = (
    PROJECT_ROOT
    / "dataset/processed/warangal_expanded_road_network.graphml"
)

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

LOCATIONS = {
    "Origin": (18.0030411, 79.5553818),
    "Destination": (17.9907956, 79.5343895),
}

print("\n========== BUILDING EXPANDED ROAD GRAPH ==========")

if not OSM_FILE.exists():
    raise FileNotFoundError(f"OSM XML not found: {OSM_FILE}")

print("OSMnx version:", ox.__version__)
print("Input:", OSM_FILE)

# Build graph from local OSM XML.
G = ox.graph_from_xml(
    filepath=OSM_FILE,
    bidirectional=False,
    simplify=True,
    retain_all=True
)

if G.number_of_nodes() == 0 or G.number_of_edges() == 0:
    raise RuntimeError("Graph is empty.")

print("\n========== GRAPH SUMMARY ==========")
print("Nodes:", f"{G.number_of_nodes():,}")
print("Edges:", f"{G.number_of_edges():,}")

components = list(nx.weakly_connected_components(G))

print("Weak components:", len(components))
print(
    "Largest component:",
    f"{max(map(len, components)):,}"
)

# Geographic bounds
nodes = list(G.nodes(data=True))

latitudes = [float(data["y"]) for _, data in nodes]
longitudes = [float(data["x"]) for _, data in nodes]

print("\n========== GEOGRAPHIC BOUNDS ==========")
print("North:", max(latitudes))
print("South:", min(latitudes))
print("East:", max(longitudes))
print("West:", min(longitudes))

# Test selected locations
print("\n========== LOCATION COVERAGE ==========")

for name, (lat, lon) in LOCATIONS.items():

    node = ox.distance.nearest_nodes(
        G,
        X=lon,
        Y=lat
    )

    data = G.nodes[node]

    distance = ox.distance.great_circle(
        lat,
        lon,
        float(data["y"]),
        float(data["x"])
    )

    print(f"\n{name}")
    print("Nearest node:", node)
    print(
        "Nearest node coordinates:",
        (data["y"], data["x"])
    )
    print(f"Distance: {distance:.2f} metres")

# Save candidate graph without touching existing graphs.
ox.save_graphml(G, OUTPUT_FILE)

print("\n========== BUILD COMPLETED ==========")
print("Saved:", OUTPUT_FILE)
