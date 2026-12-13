
import networkx as nx
import osmnx as ox
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

GRAPH_FILE = ROOT / "dataset/processed/warangal_weather_road_network.graphml"

G = ox.load_graphml(GRAPH_FILE)

largest_scc = max(nx.strongly_connected_components(G), key=len)
G = G.subgraph(largest_scc).copy()

ORIGIN = 2685169269
DESTINATION = 4192841054

LAMBDA = 5.0

D = nx.DiGraph()
D.add_nodes_from(G.nodes(data=True))

for u, v, key, data in G.edges(keys=True, data=True):

    travel_time = float(data["travel_time_minutes"])
    comfort = float(data["comfort_score"])
    distance = float(data["length"])

    weather_cost = travel_time * (
        1 + LAMBDA * (100 - comfort) / 100
    )

    if (
        not D.has_edge(u, v)
        or travel_time < D[u][v]["travel_time"]
    ):
        D.add_edge(
            u, v,
            travel_time=travel_time,
            comfort=comfort,
            distance=distance,
            weather_cost=weather_cost
        )

print("\n========== ALTERNATIVE ROUTE ANALYSIS ==========")

paths = nx.shortest_simple_paths(
    D, ORIGIN, DESTINATION, weight="travel_time"
)

for i, path in enumerate(paths):

    if i == 10:
        break

    total_time = 0
    total_distance = 0
    total_cost = 0
    weighted_comfort = 0

    for u, v in zip(path[:-1], path[1:]):

        edge = D[u][v]

        total_time += edge["travel_time"]
        total_distance += edge["distance"]
        total_cost += edge["weather_cost"]

        weighted_comfort += (
            edge["comfort"] * edge["travel_time"]
        )

    average_comfort = weighted_comfort / total_time

    print(f"\nRoute {i + 1}")
    print("Nodes:", len(path))
    print("Distance (km):", round(total_distance / 1000, 3))
    print("Travel time:", round(total_time, 3))
    print("Comfort:", round(average_comfort, 3))
    print("Weather cost:", round(total_cost, 3))

print("\n========== COMPLETED ==========")
