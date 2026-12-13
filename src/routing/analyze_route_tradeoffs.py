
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
MAX_ROUTES = 50

# Build graph, retaining minimum-time parallel edge
D = nx.DiGraph()
D.add_nodes_from(G.nodes(data=True))

for u, v, key, data in G.edges(keys=True, data=True):

    travel_time = float(data["travel_time_minutes"])
    comfort = float(data["comfort_score"])
    distance = float(data["length"])

    if not D.has_edge(u, v) or travel_time < D[u][v]["travel_time"]:
        D.add_edge(
            u, v,
            travel_time=travel_time,
            comfort=comfort,
            distance=distance
        )

print("\n========== ROUTE TRADE-OFF ANALYSIS ==========")

results = []

paths = nx.shortest_simple_paths(
    D, ORIGIN, DESTINATION, weight="travel_time"
)

for index, path in enumerate(paths):

    if index >= MAX_ROUTES:
        break

    total_time = 0
    total_distance = 0
    weighted_comfort = 0

    for u, v in zip(path[:-1], path[1:]):

        edge = D[u][v]

        total_time += edge["travel_time"]
        total_distance += edge["distance"]

        weighted_comfort += (
            edge["comfort"] * edge["travel_time"]
        )

    average_comfort = weighted_comfort / total_time

    weather_cost = total_time * (
        1 + LAMBDA * (100 - average_comfort) / 100
    )

    results.append({
        "route": index + 1,
        "distance": total_distance / 1000,
        "time": total_time,
        "comfort": average_comfort,
        "weather_cost": weather_cost
    })

fastest = min(results, key=lambda x: x["time"])
best_comfort = max(results, key=lambda x: x["comfort"])
best_weather = min(results, key=lambda x: x["weather_cost"])

for name, route in [
    ("FASTEST", fastest),
    ("HIGHEST COMFORT", best_comfort),
    ("LOWEST WEATHER COST", best_weather)
]:

    print(f"\n{name} - Route {route['route']}")
    print("Distance (km):", round(route["distance"], 3))
    print("Time (min):", round(route["time"], 3))
    print("Comfort:", round(route["comfort"], 3))
    print("Weather cost:", round(route["weather_cost"], 3))
    print(
        "Additional time (min):",
        round(route["time"] - fastest["time"], 3)
    )

print("\n========== SEARCH SUMMARY ==========")
print("Routes examined:", len(results))
print(
    "Comfort range:",
    round(min(r["comfort"] for r in results), 3),
    "to",
    round(max(r["comfort"] for r in results), 3)
)

print("\n========== COMPLETED ==========")
