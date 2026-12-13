
import osmnx as ox
import networkx as nx
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

GRAPHS = {
    "Original full graph": PROJECT_ROOT / "dataset/processed/warangal_road_network.graphml",
    "Current weather graph": PROJECT_ROOT / "dataset/processed/warangal_weather_road_network.graphml",
}

LOCATIONS = {
    "Origin": (18.0030411, 79.5553818),
    "Destination": (17.9907956, 79.5343895),
}


def inspect_graph(name, graph_path):
    print("\n" + "=" * 65)
    print(name)
    print("=" * 65)

    if not graph_path.exists():
        print(f"Graph not found: {graph_path}")
        return

    G = ox.load_graphml(graph_path)

    print(f"Nodes: {len(G.nodes):,}")
    print(f"Edges: {len(G.edges):,}")

    components = list(nx.weakly_connected_components(G))
    component_sizes = sorted(
        [len(component) for component in components],
        reverse=True
    )

    print(f"Weakly connected components: {len(components)}")
    print(f"Largest component sizes: {component_sizes[:10]}")

    for location_name, (lat, lon) in LOCATIONS.items():
        nearest_node = ox.distance.nearest_nodes(
            G,
            X=lon,
            Y=lat
        )

        node_data = G.nodes[nearest_node]

        distance = ox.distance.great_circle(
            lat,
            lon,
            node_data["y"],
            node_data["x"]
        )

        component_size = next(
            len(component)
            for component in components
            if nearest_node in component
        )

        print(f"\n{location_name}:")
        print(f"  Selected coordinates: ({lat}, {lon})")
        print(f"  Nearest node: {nearest_node}")
        print(
            f"  Nearest node coordinates: "
            f"({node_data['y']:.7f}, {node_data['x']:.7f})"
        )
        print(f"  Distance: {distance:.2f} metres")
        print(f"  Component size: {component_size:,}")


if __name__ == "__main__":
    for name, path in GRAPHS.items():
        inspect_graph(name, path)
