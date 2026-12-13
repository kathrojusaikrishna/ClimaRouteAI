
import osmnx as ox
import networkx as nx
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

GRAPH_FILE = (
    PROJECT_ROOT
    / "dataset/processed/warangal_expanded_road_network.graphml"
)

LOCATIONS = {
    "Origin": (18.0030411, 79.5553818),
    "Destination": (17.9907956, 79.5343895),
}

print("\n========== EXPANDED GRAPH VALIDATION ==========")

G = ox.load_graphml(GRAPH_FILE)

print("Nodes:", f"{G.number_of_nodes():,}")
print("Edges:", f"{G.number_of_edges():,}")

# Find nearest graph nodes
nearest = {}

for name, (lat, lon) in LOCATIONS.items():

    node = ox.distance.nearest_nodes(
        G,
        X=lon,
        Y=lat
    )

    nearest[name] = node

    data = G.nodes[node]

    distance = ox.distance.great_circle(
        lat,
        lon,
        float(data["y"]),
        float(data["x"])
    )

    print(f"\n{name}")
    print("Node:", node)
    print(f"Snap distance: {distance:.2f} metres")

# Weak connectivity
weak_components = list(
    nx.weakly_connected_components(G)
)

component_map = {}

for index, component in enumerate(weak_components):
    for node in component:
        component_map[node] = index

origin_node = nearest["Origin"]
destination_node = nearest["Destination"]

origin_component = component_map[origin_node]
destination_component = component_map[destination_node]

print("\n========== COMPONENT ANALYSIS ==========")
print("Weak components:", len(weak_components))
print(
    "Largest component:",
    max(len(c) for c in weak_components)
)

print("Origin component:", origin_component)
print("Destination component:", destination_component)

if origin_component != destination_component:
    print("\nRESULT: Locations belong to different components.")
    print("A route cannot be formed between them in this graph.")

else:
    print("\nRESULT: Locations belong to the same weak component.")

    # Directed reachability
    forward = nx.has_path(G, origin_node, destination_node)
    backward = nx.has_path(G, destination_node, origin_node)

    print("Origin -> Destination reachable:", forward)
    print("Destination -> Origin reachable:", backward)

    if forward:
        distance = nx.shortest_path_length(
            G,
            origin_node,
            destination_node,
            weight="length"
        )
        print(f"Shortest directed path: {distance / 1000:.2f} km")

    if backward:
        distance = nx.shortest_path_length(
            G,
            destination_node,
            origin_node,
            weight="length"
        )
        print(f"Reverse directed path: {distance / 1000:.2f} km")

# Road type distribution
from collections import Counter

road_types = Counter()

for _, _, data in G.edges(data=True):
    highway = data.get("highway", "unknown")

    if isinstance(highway, list):
        road_types.update(highway)
    else:
        road_types[highway] += 1

print("\n========== ROAD TYPES ==========")

for road_type, count in road_types.most_common():
    print(f"{road_type}: {count}")

print("\n========== VALIDATION COMPLETED ==========")
