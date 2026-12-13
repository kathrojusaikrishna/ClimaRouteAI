
import osmnx as ox
import networkx as nx
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = PROJECT_ROOT / "dataset" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SOURCE_FILE = OUTPUT_DIR / "warangal_road_network.graphml"
OUTPUT_FILE = OUTPUT_DIR / "warangal_expanded_road_network.graphml"

ox.settings.use_cache = True
ox.settings.log_console = True
ox.settings.timeout = 300

# Use an alternative Overpass API endpoint
ox.settings.overpass_url = "https://overpass.kumi.systems/api"

# Approximate 5 km expansion around the original graph.
# Latitude: approximately 0.045 degrees = 5 km.
# Longitude: approximately 0.047 degrees = 5 km at Warangal.

if not SOURCE_FILE.exists():
    raise FileNotFoundError(SOURCE_FILE)

G_original = ox.load_graphml(SOURCE_FILE)

nodes = list(G_original.nodes(data=True))

latitudes = [float(data["y"]) for _, data in nodes]
longitudes = [float(data["x"]) for _, data in nodes]

north = max(latitudes) + 0.045
south = min(latitudes) - 0.045
east = max(longitudes) + 0.047
west = min(longitudes) - 0.047

bbox = (west, south, east, north)

print("\n========== EXPANDED ROAD DOWNLOAD ==========")
print("OSMnx version:", ox.__version__)
print("Bounding box:", bbox)
print("Network type: all")
print("Retain all components: True")

G = ox.graph_from_bbox(
    bbox=bbox,
    network_type="all",
    simplify=True,
    retain_all=True
)

if G.number_of_nodes() == 0 or G.number_of_edges() == 0:
    raise RuntimeError("Downloaded graph is empty.")

components = list(nx.weakly_connected_components(G))

print("\n========== GRAPH SUMMARY ==========")
print("Nodes:", G.number_of_nodes())
print("Edges:", G.number_of_edges())
print("Weak components:", len(components))
print(
    "Largest component:",
    max(len(component) for component in components)
)

print("\n========== SELECTED LOCATION COVERAGE ==========")

locations = {
    "Origin": (18.0030411, 79.5553818),
    "Destination": (17.9907956, 79.5343895),
}

for name, (lat, lon) in locations.items():
    node = ox.distance.nearest_nodes(
        G,
        X=lon,
        Y=lat
    )

    data = G.nodes[node]

    distance = ox.distance.great_circle(
        lat,
        lon,
        data["y"],
        data["x"]
    )

    print(f"{name}:")
    print(f"  Nearest node: {node}")
    print(f"  Distance: {distance:.2f} metres")

print("\nSaving expanded graph...")
ox.save_graphml(G, OUTPUT_FILE)

print("\nDownload completed:")
print(OUTPUT_FILE)
