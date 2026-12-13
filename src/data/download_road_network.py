
import os
import osmnx as ox
import networkx as nx

from pathlib import Path
from collections import Counter


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = PROJECT_ROOT / "dataset" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "warangal_road_network.graphml"

BACKUP_FILE = OUTPUT_DIR / "warangal_road_network_drive_backup.graphml"

PLACE = "Warangal, Telangana, India"


# --------------------------------------------------
# OSMNX CONFIGURATION
# --------------------------------------------------

ox.settings.use_cache = True
ox.settings.log_console = True
ox.settings.timeout = 180


# --------------------------------------------------
# BACKUP EXISTING NETWORK
# --------------------------------------------------

if OUTPUT_FILE.exists():

    if not BACKUP_FILE.exists():

        print("Creating backup of existing road network...")

        G_old = ox.load_graphml(OUTPUT_FILE)

        ox.save_graphml(G_old, BACKUP_FILE)

        print("Backup saved:", BACKUP_FILE)

    else:

        print("Existing backup found:", BACKUP_FILE)


# --------------------------------------------------
# DOWNLOAD COMPREHENSIVE ROAD NETWORK
# --------------------------------------------------

print("\n========== DOWNLOADING WARANGAL ROAD NETWORK ==========")

print("Place:", PLACE)
print("Network type: all")
print("Retaining disconnected components: True")

G = ox.graph_from_place(
    PLACE,
    network_type="all",
    simplify=True,
    retain_all=True
)


# --------------------------------------------------
# VALIDATE GRAPH
# --------------------------------------------------

if G.number_of_nodes() == 0 or G.number_of_edges() == 0:

    raise RuntimeError(
        "Downloaded graph is empty. Check the OSM download."
    )


# --------------------------------------------------
# NETWORK STATISTICS
# --------------------------------------------------

print("\n========== NETWORK SUMMARY ==========")

print("Nodes:", G.number_of_nodes())
print("Edges:", G.number_of_edges())
print("Directed:", G.is_directed())
print("CRS:", G.graph.get("crs"))


# --------------------------------------------------
# ROAD TYPE DISTRIBUTION
# --------------------------------------------------

highway_counts = Counter()

for _, _, data in G.edges(data=True):

    highway = data.get("highway", "unknown")

    if isinstance(highway, list):

        for road_type in highway:
            highway_counts[road_type] += 1

    else:

        highway_counts[highway] += 1


print("\n========== ROAD TYPE DISTRIBUTION ==========")

for road_type, count in highway_counts.most_common():

    print(f"{road_type}: {count}")


# --------------------------------------------------
# CONNECTIVITY
# --------------------------------------------------

print("\n========== CONNECTIVITY ==========")

weak_components = list(
    nx.weakly_connected_components(G)
)

strong_components = list(
    nx.strongly_connected_components(G)
)

print("Weak components:", len(weak_components))
print("Strong components:", len(strong_components))

largest_weak = max(
    weak_components,
    key=len
)

print(
    "Largest weak component:",
    len(largest_weak)
)

print(
    "Largest weak component percentage:",
    round(
        len(largest_weak) / G.number_of_nodes() * 100,
        2
    ),
    "%"
)


# --------------------------------------------------
# GEOGRAPHIC BOUNDS
# --------------------------------------------------

nodes = list(G.nodes(data=True))

latitudes = [
    float(data["y"])
    for _, data in nodes
]

longitudes = [
    float(data["x"])
    for _, data in nodes
]

print("\n========== GEOGRAPHIC BOUNDS ==========")

print("North:", max(latitudes))
print("South:", min(latitudes))
print("East:", max(longitudes))
print("West:", min(longitudes))


# --------------------------------------------------
# SAVE GRAPH
# --------------------------------------------------

print("\nSaving comprehensive road network...")

ox.save_graphml(G, OUTPUT_FILE)

print("\n========== DOWNLOAD COMPLETED ==========")

print("Saved to:", OUTPUT_FILE)
print("Nodes:", G.number_of_nodes())
print("Edges:", G.number_of_edges())
