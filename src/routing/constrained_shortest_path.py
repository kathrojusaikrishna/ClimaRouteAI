
import osmnx as ox
import networkx as nx
import pandas as pd
import heapq

from pathlib import Path
from itertools import count


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

GRAPH_FILE = (
    PROJECT_ROOT
    / "dataset/processed/warangal_driving_weather_graph.graphml"
)

OUTPUT_DIR = PROJECT_ROOT / "reports/routing"

FASTEST_OUTPUT = OUTPUT_DIR / "fastest_route.csv"
WEATHER_OUTPUT = OUTPUT_DIR / "weather_aware_route.csv"

DETOUR_LIMIT = 1.15

ORIGIN = 245642390
DESTINATION = 8169550647


# ============================================================
# LOAD AND PREPARE GRAPH
# ============================================================

def load_graph():

    print("Loading driving graph...")

    G = ox.load_graphml(GRAPH_FILE)

    # Keep largest strongly connected component.
    largest_scc = max(
        nx.strongly_connected_components(G),
        key=len
    )

    G = G.subgraph(largest_scc).copy()

    # Convert GraphML attributes into numeric values.
    numeric_attributes = [
        "travel_time_minutes",
        "weather_cost",
        "comfort_score",
        "length",
        "rain_probability",
        "apparent_temperature",
        "wind_speed_10m",
        "wind_gusts_10m",
        "relative_humidity_2m",
        "precipitation",
        "estimated_speed_kmh"
    ]

    for u, v, key, data in G.edges(keys=True, data=True):

        for attr in numeric_attributes:

            if attr not in data:
                raise ValueError(
                    f"Missing edge attribute: {attr}"
                )

            data[attr] = float(data[attr])

    print("Routing graph nodes:", G.number_of_nodes())
    print("Routing graph edges:", G.number_of_edges())

    return G


# ============================================================
# SELECT BEST PARALLEL EDGE
# ============================================================

def get_best_edge(edge_data):

    return min(
        edge_data.values(),
        key=lambda edge: edge["travel_time_minutes"]
    )


# ============================================================
# FASTEST ROUTE
# ============================================================

def fastest_route(G, origin, destination):

    route = nx.shortest_path(
        G,
        source=origin,
        target=destination,
        weight="travel_time_minutes"
    )

    total_time = 0.0

    for u, v in zip(route[:-1], route[1:]):

        edge = get_best_edge(
            G.get_edge_data(u, v)
        )

        total_time += edge["travel_time_minutes"]

    return route, total_time


# ============================================================
# WEATHER-AWARE CONSTRAINED ROUTING
# ============================================================

def constrained_route(
    G,
    origin,
    destination,
    detour_limit=1.15
):

    _, fastest_time = fastest_route(
        G,
        origin,
        destination
    )

    time_budget = fastest_time * detour_limit

    print("\nFastest travel time:", round(fastest_time, 2))
    print("Allowed travel time:", round(time_budget, 2))

    # Label structure:
    # node, travel time, discomfort cost, parent label.

    labels = {}

    labels_at_node = {}

    label_counter = count()

    start_id = next(label_counter)

    labels[start_id] = {
        "node": origin,
        "time": 0.0,
        "cost": 0.0,
        "parent": None
    }

    labels_at_node[origin] = [start_id]

    # Priority queue ordered by weather discomfort.
    queue = [
        (0.0, 0.0, start_id)
    ]

    while queue:

        cost, travel_time, label_id = heapq.heappop(queue)

        current = labels[label_id]

        node = current["node"]

        # Skip stale queue entries.
        if (
            cost > current["cost"] + 1e-9
            or travel_time > current["time"] + 1e-9
        ):
            continue

        if node == destination:
            continue

        for neighbor, edge_data in G[node].items():

            edge = get_best_edge(edge_data)

            edge_time = edge["travel_time_minutes"]

            edge_cost = edge["weather_cost"]

            new_time = travel_time + edge_time

            # Enforce travel-time constraint.
            if new_time > time_budget:
                continue

            new_cost = cost + edge_cost

            existing_ids = labels_at_node.get(
                neighbor,
                []
            )

            # Check whether an existing label dominates.
            dominated = any(
                labels[i]["time"] <= new_time + 1e-9
                and labels[i]["cost"] <= new_cost + 1e-9
                for i in existing_ids
            )

            if dominated:
                continue

            # Remove labels dominated by the new label.
            survivors = [
                i
                for i in existing_ids
                if not (
                    new_time <= labels[i]["time"] + 1e-9
                    and new_cost <= labels[i]["cost"] + 1e-9
                )
            ]

            new_id = next(label_counter)

            labels[new_id] = {
                "node": neighbor,
                "time": new_time,
                "cost": new_cost,
                "parent": label_id
            }

            labels_at_node[neighbor] = (
                survivors + [new_id]
            )

            heapq.heappush(
                queue,
                (new_cost, new_time, new_id)
            )

    destination_ids = labels_at_node.get(
        destination,
        []
    )

    if not destination_ids:

        raise nx.NetworkXNoPath(
            "No route satisfies the travel-time constraint."
        )

    # Select feasible route with minimum discomfort.
    best_id = min(
        destination_ids,
        key=lambda i: labels[i]["cost"]
    )

    # Reconstruct selected route.
    route = []

    current_id = best_id

    while current_id is not None:

        route.append(
            labels[current_id]["node"]
        )

        current_id = labels[current_id]["parent"]

    route.reverse()

    best_label = labels[best_id]

    return {
        "route": route,
        "fastest_time": fastest_time,
        "allowed_time": time_budget,
        "selected_time": best_label["time"],
        "weather_cost": best_label["cost"]
    }


# ============================================================
# ROUTE METRICS
# ============================================================

def calculate_route_metrics(G, route):

    total_distance = 0.0
    total_time = 0.0

    weighted_comfort = 0.0
    weighted_rain_probability = 0.0
    weighted_apparent_temperature = 0.0
    weighted_wind_speed = 0.0
    weighted_wind_gusts = 0.0

    for u, v in zip(route[:-1], route[1:]):

        edge = get_best_edge(
            G.get_edge_data(u, v)
        )

        distance = edge["length"]

        travel_time = edge["travel_time_minutes"]

        comfort = edge["comfort_score"]

        rain_probability = edge["rain_probability"]

        apparent_temperature = edge["apparent_temperature"]

        wind_speed = edge["wind_speed_10m"]

        wind_gusts = edge["wind_gusts_10m"]

        total_distance += distance

        total_time += travel_time

        weighted_comfort += comfort * travel_time

        weighted_rain_probability += (
            rain_probability * travel_time
        )

        weighted_apparent_temperature += (
            apparent_temperature * travel_time
        )

        weighted_wind_speed += (
            wind_speed * travel_time
        )

        weighted_wind_gusts += (
            wind_gusts * travel_time
        )

    if total_time == 0:

        raise ValueError("Route has zero travel time.")

    return {
        "distance_km": total_distance / 1000,

        "travel_time_minutes": total_time,

        "average_comfort": weighted_comfort / total_time,

        "average_rain_probability": (
            weighted_rain_probability / total_time
        ),

        "average_apparent_temperature": (
            weighted_apparent_temperature / total_time
        ),

        "average_wind_speed": (
            weighted_wind_speed / total_time
        ),

        "average_wind_gusts": (
            weighted_wind_gusts / total_time
        ),

        "number_of_nodes": len(route)
    }


# ============================================================
# SAVE ROUTE
# ============================================================

def save_route(route, output_file):

    pd.DataFrame({

        "sequence": range(len(route)),

        "node_id": route

    }).to_csv(output_file, index=False)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    G = load_graph()

    if ORIGIN not in G or DESTINATION not in G:

        raise ValueError(
            "Origin or destination is outside the largest SCC."
        )

    # --------------------------------------------------------
    # 1. Fastest route
    # --------------------------------------------------------

    print("\nCalculating fastest route...")

    fastest_path, fastest_time = fastest_route(
        G,
        ORIGIN,
        DESTINATION
    )

    fastest_metrics = calculate_route_metrics(
        G,
        fastest_path
    )

    # --------------------------------------------------------
    # 2. Weather-aware route
    # --------------------------------------------------------

    print("\nCalculating weather-aware route...")

    result = constrained_route(
        G,
        ORIGIN,
        DESTINATION,
        DETOUR_LIMIT
    )

    weather_path = result["route"]

    weather_metrics = calculate_route_metrics(
        G,
        weather_path
    )

    # --------------------------------------------------------
    # 3. Compare routes
    # --------------------------------------------------------

    detour_percentage = (
        weather_metrics["travel_time_minutes"]
        / fastest_metrics["travel_time_minutes"]
        - 1
    ) * 100

    comfort_improvement = (
        weather_metrics["average_comfort"]
        - fastest_metrics["average_comfort"]
    )

    print("\n========== ROUTE COMPARISON ==========")

    print("\nFASTEST ROUTE")

    for key, value in fastest_metrics.items():

        print(f"{key}: {value:.4f}" if isinstance(value, float)
              else f"{key}: {value}")

    print("\nWEATHER-AWARE ROUTE")

    for key, value in weather_metrics.items():

        print(f"{key}: {value:.4f}" if isinstance(value, float)
              else f"{key}: {value}")

    print("\n========== IMPROVEMENT ==========")

    print(
        "Additional travel time:",
        round(
            weather_metrics["travel_time_minutes"]
            - fastest_metrics["travel_time_minutes"],
            3
        ),
        "minutes"
    )

    print(
        "Detour percentage:",
        round(detour_percentage, 2),
        "%"
    )

    print(
        "Comfort improvement:",
        round(comfort_improvement, 4)
    )

    print(
        "Fastest route discomfort:",
        round(
            sum(
                get_best_edge(G.get_edge_data(u, v))["weather_cost"]
                for u, v in zip(fastest_path[:-1], fastest_path[1:])
            ),
            4
        )
    )

    print(
        "Weather-aware discomfort:",
        round(result["weather_cost"], 4)
    )

    print(
        "Routes are identical:",
        fastest_path == weather_path
    )

    # --------------------------------------------------------
    # 4. Save outputs
    # --------------------------------------------------------

    save_route(
        fastest_path,
        FASTEST_OUTPUT
    )

    save_route(
        weather_path,
        WEATHER_OUTPUT
    )

    print("\n========== FILES SAVED ==========")

    print("Fastest route:", FASTEST_OUTPUT)

    print("Weather-aware route:", WEATHER_OUTPUT)
