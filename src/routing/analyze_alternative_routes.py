
import sys
import networkx as nx

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.routing.route_service_expanded import (
    RouteService,
    DETOUR_LIMIT
)


def analyze_alternatives():

    service = RouteService()

    # ------------------------------------------
    # TEST LOCATIONS
    # ------------------------------------------

    origin = {
        "latitude": 18.0030411,
        "longitude": 79.5553818
    }

    destination = {
        "latitude": 17.9907956,
        "longitude": 79.5343895
    }

    # ------------------------------------------
    # PERSONALIZED USER PREFERENCES
    # ------------------------------------------

    preferences = {
        "preferred_temperature": 27,
        "cold_sensitivity": 0.95,
        "heat_sensitivity": 0.2,
        "rain_sensitivity": 0.8,
        "wind_gust_sensitivity": 0.5
    }

    # ------------------------------------------
    # BUILD PERSONALIZED GRAPH
    # ------------------------------------------

    graph = service.build_personalized_graph(
        preferences
    )

    source, origin_snap = service.nearest_node(
        origin["latitude"],
        origin["longitude"]
    )

    target, destination_snap = service.nearest_node(
        destination["latitude"],
        destination["longitude"]
    )

    print("\n========== ROUTE ALTERNATIVE ANALYSIS ==========")

    print("Origin:", source)
    print("Destination:", target)

    print("Origin snap distance:", round(origin_snap, 2), "m")
    print("Destination snap distance:", round(destination_snap, 2), "m")

    # ------------------------------------------
    # FASTEST ROUTE
    # ------------------------------------------

    fastest_route = nx.shortest_path(
        graph,
        source,
        target,
        weight="travel_time_minutes"
    )

    fastest_metrics = service.route_metrics(
        graph,
        fastest_route,
        "personalized_comfort",
        "travel_time_minutes"
    )

    fastest_time = fastest_metrics["travel_time_minutes"]

    allowed_time = fastest_time * (1 + DETOUR_LIMIT)

    print("\n========== TIME CONSTRAINT ==========")

    print("Fastest time:", fastest_time, "minutes")
    print("Detour limit:", DETOUR_LIMIT * 100, "%")
    print("Maximum allowed time:", round(allowed_time, 2), "minutes")

    # ------------------------------------------
    # CONVERT MULTIGRAPH TO DIGRAPH
    # ------------------------------------------
    # shortest_simple_paths does not support MultiDiGraph.
    # Retain the fastest parallel edge for each node pair.
    # Its personalized comfort is retained for evaluation.

    D = nx.DiGraph()

    D.add_nodes_from(graph.nodes(data=True))

    for u, v, key, data in graph.edges(
        keys=True,
        data=True
    ):

        travel_time = float(data["travel_time_minutes"])

        if D.has_edge(u, v):

            if travel_time >= D[u][v]["travel_time_minutes"]:
                continue

        D.add_edge(
            u,
            v,
            travel_time_minutes=travel_time,
            length=float(data["length"]),
            personalized_comfort=float(
                data["personalized_comfort"]
            ),
            personalized_cost=float(
                data["personalized_cost"]
            )
        )

    # ------------------------------------------
    # GENERATE CANDIDATE ROUTES
    # ------------------------------------------

    candidates = nx.shortest_simple_paths(
        D,
        source,
        target,
        weight="travel_time_minutes"
    )

    results = []

    MAX_CANDIDATES = 100

    for index, route in enumerate(candidates):

        if index >= MAX_CANDIDATES:
            break

        total_time = 0
        total_distance = 0
        weighted_comfort = 0
        minimum_comfort = 100

        for u, v in zip(route[:-1], route[1:]):

            edge = D[u][v]

            travel_time = edge["travel_time_minutes"]
            comfort = edge["personalized_comfort"]

            total_time += travel_time
            total_distance += edge["length"]

            weighted_comfort += comfort * travel_time

            minimum_comfort = min(
                minimum_comfort,
                comfort
            )

        average_comfort = (
            weighted_comfort / total_time
            if total_time > 0 else 0
        )

        # Enforce the 15% detour constraint.

        if total_time > allowed_time:
            continue

        results.append({
            "route_number": index + 1,
            "distance_km": total_distance / 1000,
            "travel_time_minutes": total_time,
            "average_comfort": average_comfort,
            "minimum_comfort": minimum_comfort,
            "number_of_nodes": len(route)
        })

    # ------------------------------------------
    # DISPLAY RESULTS
    # ------------------------------------------

    if not results:

        print("\nNo eligible alternative routes found.")
        return

    results.sort(
        key=lambda item: item["average_comfort"],
        reverse=True
    )

    print("\n========== ALTERNATIVE ROUTE RESULTS ==========")

    print("Eligible routes found:", len(results))

    print("\nTOP 10 ROUTES BY PERSONALIZED COMFORT")

    for item in results[:10]:

        print(
            f"\nRoute {item['route_number']}"
        )

        print(
            "Distance:",
            round(item["distance_km"], 3),
            "km"
        )

        print(
            "Travel time:",
            round(item["travel_time_minutes"], 3),
            "minutes"
        )

        print(
            "Average comfort:",
            round(item["average_comfort"], 3)
        )

        print(
            "Minimum comfort:",
            round(item["minimum_comfort"], 3)
        )

        print(
            "Nodes:",
            item["number_of_nodes"]
        )

    # ------------------------------------------
    # COMPARE WITH FASTEST ROUTE
    # ------------------------------------------

    best = results[0]

    print("\n========== FINAL COMPARISON ==========")

    print(
        "Fastest route comfort:",
        fastest_metrics["average_comfort"]
    )

    print(
        "Best alternative comfort:",
        round(best["average_comfort"], 3)
    )

    print(
        "Comfort improvement:",
        round(
            best["average_comfort"]
            - fastest_metrics["average_comfort"],
            3
        )
    )

    print(
        "Additional travel time:",
        round(
            best["travel_time_minutes"]
            - fastest_time,
            3
        ),
        "minutes"
    )

    print("\n========== ANALYSIS COMPLETED ==========")


if __name__ == "__main__":
    analyze_alternatives()
