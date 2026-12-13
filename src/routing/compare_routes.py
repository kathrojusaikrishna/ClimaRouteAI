
import osmnx as ox
import networkx as nx
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

GRAPH_FILE = (
    PROJECT_ROOT / "dataset/processed/"
    "warangal_weather_road_network.graphml"
)

LAMBDA = 2.0

G = ox.load_graphml(GRAPH_FILE)

# Keep largest strongly connected component
largest_scc = max(
    nx.strongly_connected_components(G),
    key=len
)

G = G.subgraph(largest_scc).copy()

# Convert edge attributes and calculate weather cost
for u, v, key, data in G.edges(keys=True, data=True):

    travel_time = float(data["travel_time_minutes"])
    comfort = float(data["comfort_score"])

    data["travel_time_minutes"] = travel_time
    data["comfort_score"] = comfort

    data["weather_cost"] = (
        travel_time *
        (1 + LAMBDA * (100 - comfort) / 100)
    )

# Test coordinates
origin_lat, origin_lon = 17.9689, 79.5941
destination_lat, destination_lon = 17.9784, 79.6000

origin = ox.distance.nearest_nodes(
    G, X=origin_lon, Y=origin_lat
)

destination = ox.distance.nearest_nodes(
    G, X=destination_lon, Y=destination_lat
)

print("\n========== ROUTE COMPARISON ==========")
print("Origin:", origin)
print("Destination:", destination)

# Fastest route
fastest_route = nx.shortest_path(
    G,
    source=origin,
    target=destination,
    weight="travel_time_minutes",
    method="dijkstra"
)

# Weather-comfort route
comfortable_route = nx.shortest_path(
    G,
    source=origin,
    target=destination,
    weight="weather_cost",
    method="dijkstra"
)


def route_metrics(route):

    total_distance = 0
    total_time = 0
    weighted_comfort = 0

    for u, v in zip(route[:-1], route[1:]):

        parallel_edges = G.get_edge_data(u, v)

        data = min(
            parallel_edges.values(),
            key=lambda item: float(item["travel_time_minutes"])
        )

        distance = float(data["length"])
        travel_time = float(data["travel_time_minutes"])
        comfort = float(data["comfort_score"])

        total_distance += distance
        total_time += travel_time
        weighted_comfort += comfort * travel_time

    return {
        "distance_km": total_distance / 1000,
        "travel_time_min": total_time,
        "average_comfort": weighted_comfort / total_time,
        "nodes": len(route)
    }


for name, route in [
    ("FASTEST ROUTE", fastest_route),
    ("WEATHER-COMFORT ROUTE", comfortable_route)
]:

    metrics = route_metrics(route)

    print(f"\n{name}")

    for key, value in metrics.items():
        print(f"{key}: {value:.2f}" if isinstance(value, float) else f"{key}: {value}")

print("\n========== COMPARISON COMPLETED ==========")
