
import osmnx as ox
import networkx as nx
import random
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

GRAPH_FILE = (
    PROJECT_ROOT / "dataset/processed"
    / "warangal_driving_weather_graph.graphml"
)

print("Loading driving graph...")
G = ox.load_graphml(GRAPH_FILE)

print("\n========== CONNECTIVITY ==========")
print("Nodes:", G.number_of_nodes())
print("Edges:", G.number_of_edges())
print("Weak components:", nx.number_weakly_connected_components(G))
print("Strong components:", nx.number_strongly_connected_components(G))

largest_scc = max(
    nx.strongly_connected_components(G),
    key=len
)

print("Largest strongly connected component:", len(largest_scc))

print(
    "Percentage in largest SCC:",
    round(len(largest_scc) / G.number_of_nodes() * 100, 2),
    "%"
)

# Keep largest SCC.
H = G.subgraph(largest_scc).copy()

# Convert GraphML string attributes to numeric values.
for u, v, key, data in H.edges(keys=True, data=True):
    data["travel_time_minutes"] = float(
        data["travel_time_minutes"]
    )
    data["length"] = float(data.get("length", 0))

nodes = list(H.nodes())
random.seed(42)

print("\n========== ROUTE REACHABILITY TEST ==========")

successful = 0
failed = 0

for i in range(10):
    origin, destination = random.sample(nodes, 2)

    try:
        route = nx.shortest_path(
            H,
            source=origin,
            target=destination,
            weight="travel_time_minutes"
        )

        # MultiDiGraph may contain parallel edges.
        distance_km = 0
        travel_time = 0

        for u, v in zip(route[:-1], route[1:]):
            edge_options = H.get_edge_data(u, v)

            best_edge = min(
                edge_options.values(),
                key=lambda e: float(e["travel_time_minutes"])
            )

            distance_km += float(best_edge["length"]) / 1000
            travel_time += float(best_edge["travel_time_minutes"])

        print(
            f"Test {i + 1}: SUCCESS | "
            f"Distance={distance_km:.2f} km | "
            f"Time={travel_time:.2f} min | "
            f"Nodes={len(route)}"
        )

        successful += 1

    except nx.NetworkXNoPath:
        print(f"Test {i + 1}: NO PATH")
        failed += 1

print("\n========== FINAL RESULT ==========")
print("Successful routes:", successful)
print("Failed routes:", failed)
