
import networkx as nx
import osmnx as ox
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

GRAPH_FILE = (
    ROOT / "dataset/processed/"
    "warangal_weather_road_network.graphml"
)

G = ox.load_graphml(GRAPH_FILE)

largest_scc = max(
    nx.strongly_connected_components(G),
    key=len
)

G = G.subgraph(largest_scc).copy()

ORIGIN = 2685169269
DESTINATION = 4192841054

# Higher lambda means greater importance to weather comfort.
LAMBDA = 5.0

fast_graph = nx.DiGraph()
weather_graph = nx.DiGraph()

fast_graph.add_nodes_from(G.nodes(data=True))
weather_graph.add_nodes_from(G.nodes(data=True))

for u, v, key, data in G.edges(keys=True, data=True):

    travel_time = float(data["travel_time_minutes"])
    distance = float(data["length"])
    comfort = float(data["comfort_score"])

    weather_cost = travel_time * (
        1 + LAMBDA * (100 - comfort) / 100
    )

    edge_data = {
        "travel_time": travel_time,
        "distance": distance,
        "comfort": comfort,
        "weather_cost": weather_cost
    }

    # Fastest graph: retain minimum travel-time edge
    if (
        not fast_graph.has_edge(u, v)
        or travel_time < fast_graph[u][v]["travel_time"]
    ):
        fast_graph.add_edge(u, v, **edge_data)

    # Weather graph: retain minimum weather-cost edge
    if (
        not weather_graph.has_edge(u, v)
        or weather_cost < weather_graph[u][v]["weather_cost"]
    ):
        weather_graph.add_edge(u, v, **edge_data)


def calculate_metrics(graph, path):

    total_time = 0
    total_distance = 0
    total_weather_cost = 0
    weighted_comfort = 0

    for u, v in zip(path[:-1], path[1:]):

        edge = graph[u][v]

        total_time += edge["travel_time"]
        total_distance += edge["distance"]
        total_weather_cost += edge["weather_cost"]

        weighted_comfort += (
            edge["comfort"] * edge["travel_time"]
        )

    average_comfort = (
        weighted_comfort / total_time
        if total_time else 0
    )

    return {
        "nodes": len(path),
        "distance_km": total_distance / 1000,
        "time": total_time,
        "comfort": average_comfort,
        "weather_cost": total_weather_cost
    }


fast_path = nx.shortest_path(
    fast_graph,
    ORIGIN,
    DESTINATION,
    weight="travel_time"
)

weather_path = nx.shortest_path(
    weather_graph,
    ORIGIN,
    DESTINATION,
    weight="weather_cost"
)

fast_metrics = calculate_metrics(fast_graph, fast_path)
weather_metrics = calculate_metrics(weather_graph, weather_path)

print("\n========== ROUTE COMPARISON ==========")

for name, metrics in [
    ("FASTEST ROUTE", fast_metrics),
    ("WEATHER-AWARE ROUTE", weather_metrics)
]:

    print(f"\n{name}")
    print("Nodes:", metrics["nodes"])
    print("Distance (km):", round(metrics["distance_km"], 3))
    print("Travel time (min):", round(metrics["time"], 3))
    print("Average comfort:", round(metrics["comfort"], 3))
    print("Weather cost:", round(metrics["weather_cost"], 3))

print("\n========== DIFFERENCE ==========")

print(
    "Additional travel time (min):",
    round(weather_metrics["time"] - fast_metrics["time"], 3)
)

print(
    "Comfort improvement:",
    round(weather_metrics["comfort"] - fast_metrics["comfort"], 3)
)

print("\n========== COMPLETED ==========")
